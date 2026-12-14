//! One deliberately opt-in real native proof; run under the shared resource cap.
use sha2::{Digest, Sha256};
use std::time::Instant;
use zkml_proto::{
    adamw_native_private_pcs::FreshCommitment, goldilocks::Goldilocks as B,
    hash_pcs::LigeroCommitment, private_training::tiny_transformer_inputs as prover,
};
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    private_training::{argument, tiny_transformer as tiny, tiny_transformer_inputs as input},
};

fn expected(tokens: &FreshCommitment, labels: &FreshCommitment) -> tiny::Statement {
    let roots = tiny::role_specs()
        .iter()
        .enumerate()
        .map(|(index, spec)| match spec.role {
            tiny::Role::Tokens => tokens.public_root(),
            tiny::Role::Labels => labels.public_root(),
            _ => Root {
                variables: pcs::MIN_VARIABLES,
                commitment: LigeroCommitment::with_hiding([index as u8 + 1; 32], true),
            },
        })
        .collect::<Vec<_>>();
    tiny::statement_with_roots([0x83; 32], &roots).unwrap()
}

#[test]
#[ignore = "real native PCS/GKR/LogUp proof; coordinate one proof job, RAYON_NUM_THREADS=4"]
fn native_token_real_private_proof_roundtrip_and_statement_tampering() {
    let started = Instant::now();
    let tokens = [1u32, 1, 3, 1];
    let labels = [1u32, 3, 1, 1];
    let token_state = FreshCommitment::commit(&tokens.map(B::from)).unwrap();
    let label_state = FreshCommitment::commit(&labels.map(B::from)).unwrap();
    let expected = expected(&token_state, &label_state);
    let component = input::Component::TokenBinding;
    let committing_seconds = started.elapsed().as_secs_f64();
    let proving = Instant::now();
    let live = prover::prove(
        &expected,
        component,
        &[&tokens, &labels],
        &[&token_state, &label_state],
    )
    .unwrap();
    let proving_seconds = proving.elapsed().as_secs_f64();
    let serialization = Instant::now();
    let bytes = argument::proof_to_bytes(&live.proof);
    let serialization_seconds = serialization.elapsed().as_secs_f64();
    let verification = Instant::now();
    let decoded = argument::proof_from_bytes(&bytes).unwrap();
    input::verify(&expected, component, &decoded).unwrap();
    let verification_seconds = verification.elapsed().as_secs_f64();
    assert_eq!(argument::proof_to_bytes(&decoded), bytes);
    let mut changed_run = expected.clone();
    changed_run.run[0] ^= 1;
    assert!(input::verify(&changed_run, component, &decoded).is_err());
    let mut changed_unrelated_root = expected.clone();
    changed_unrelated_root.boundaries[1].root.root = [0xa5; 32];
    assert!(input::verify(&changed_unrelated_root, component, &decoded).is_err());
    let mut bad = decoded;
    bad.arithmetic_statement.context[0] ^= 1;
    assert!(input::verify(&expected, component, &bad).is_err());
    assert_eq!(
        tiny::require_complete_proof(&expected),
        Err(tiny::Error::ArithmeticNotImplemented)
    );
    let proof_sha256 = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let result = serde_json::json!({
        "scope": "real native TokenBinding component proof only",
        "fixture": "repeated tokens [1,1,3,1] and rolled labels [1,3,1,1]",
        "unrelated_context_roots": "synthetic distinct roots; no full-transformer claim",
        "proof_bytes": bytes.len(),
        "proof_sha256": proof_sha256,
        "committing_seconds": committing_seconds,
        "proving_seconds": proving_seconds,
        "serialization_seconds": serialization_seconds,
        "decode_and_verification_seconds": verification_seconds,
        "accepted": true,
        "rejections": ["changed run", "changed unrelated root", "changed proof context"],
        "whole_transformer_acceptance": "ArithmeticNotImplemented"
    });
    eprintln!("{}", serde_json::to_string_pretty(&result).unwrap());
    if let Some(path) = std::env::var_os("TINY_TRANSFORMER_TOKEN_EVIDENCE") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("token.proof"), bytes).unwrap();
        std::fs::write(path.join("statement.bin"), expected.to_bytes()).unwrap();
        std::fs::write(
            path.join("RESULT.json"),
            serde_json::to_vec_pretty(&result).unwrap(),
        )
        .unwrap();
    }
}
