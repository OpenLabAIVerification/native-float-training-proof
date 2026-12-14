//! Explicitly declassified development fixture. The producer API keeps these
//! encodings private; only this test's separate fixture record publishes them.
use super::*;
use ark_ff::One;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, process::Command, time::Instant};
use zkml_reduction::{
    adamw_native_private_pcs as pcs,
    private_training::{argument as verifier, fp8_conversion as conversion},
};

const RAW: [u32; 8] = [
    0xbe8ed526, 0, 0x80000000, 1, 0x80000001, 0x3d808000, 0x3e880000, 0x3e880001,
];
const BF16: [u32; 8] = [
    0xbe8f0000, 0, 0x80000000, 0, 0x80000000, 0x3d800000, 0x3e880000, 0x3e880000,
];
const FP8: [u8; 8] = [0xa9, 0, 0x80, 0, 0x80, 0x18, 0x28, 0x28];
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn scope() -> conversion::Scope {
    conversion::Scope {
        profile: conversion::CPU_PROFILE,
        run: [0x12; 32],
        first_coordinate: 0,
        count: 8,
    }
}

#[test]
fn conversion_fixture_matches_stock_compiled_cpu_cast_capture() {
    let compiled = conversion::compile(&RAW).unwrap();
    assert_eq!(compiled.bf16_words, BF16);
    assert_eq!(compiled.fp8_codes, FP8);
    let direct = zkml_reduction::adamw_ssa::fp8_conversion::e4m3fn_rne(RAW[7]).unwrap();
    assert_eq!(direct, 0x29);
    assert_ne!(
        direct, compiled.fp8_codes[7],
        "BF16 staging must not be bypassed"
    );
    assert_eq!(
        compiled.circuit.program,
        conversion::approved(&scope()).unwrap().0
    );
}

#[test]
#[ignore = "generates a real masked private proof; explicitly run one proof job at a time"]
fn accepted_private_conversion_saved_and_independently_verified() {
    let output = PathBuf::from(
        std::env::var_os("FP8_CONVERSION_OUTPUT").expect("fresh output directory required"),
    );
    std::fs::create_dir(&output).expect("never overwrite historical proof evidence");
    let executable = PathBuf::from(
        std::env::var_os("FP8_CONVERSION_VERIFIER")
            .expect("separately built reduction-only verifier required"),
    );
    let s = scope();
    let compiled = conversion::compile(&RAW).unwrap();
    assert_eq!(compiled.bf16_words, BF16);
    assert_eq!(compiled.fp8_codes, FP8);
    let started = Instant::now();
    let live = prove(&s, &RAW).unwrap();
    let prove_and_internal_verify_seconds = started.elapsed().as_secs_f64();
    let statement = conversion::statement_to_bytes(&live.statement);
    let encoded = conversion::proof_to_bytes(&live.argument.proof);
    std::fs::write(
        output.join("PROOF_SIZE.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "proof_bytes": encoded.len(), "maximum_proof_bytes": conversion::MAX_PROOF_BYTES,
            "prove_and_internal_verify_seconds": prove_and_internal_verify_seconds,
            "accepted_by_producer_and_approved_verifier_before_serialization": true,
        }))
        .unwrap(),
    )
    .unwrap();
    println!("FP8_PRIVATE_CONVERSION_BYTES {}", encoded.len());
    assert!(encoded.len() <= conversion::MAX_PROOF_BYTES);
    let statement_path = output.join("expected.statement");
    let proof_path = output.join("conversion.proof");
    std::fs::write(&statement_path, &statement).unwrap();
    std::fs::write(&proof_path, &encoded).unwrap();
    let decoded_statement = conversion::statement_from_bytes(&statement).unwrap();
    let decoded = conversion::proof_from_bytes(&encoded).unwrap();
    assert_eq!(
        conversion::statement_to_bytes(&decoded_statement),
        statement
    );
    assert_eq!(conversion::proof_to_bytes(&decoded), encoded);
    let start = Instant::now();
    conversion::verify(&decoded_statement, &decoded).unwrap();
    let verify_seconds = start.elapsed().as_secs_f64();
    std::fs::write(output.join("DECLASSIFIED_FIXTURE.json"), serde_json::to_vec_pretty(&serde_json::json!({
        "fixture_values_explicitly_declassified":true, "raw_fp32":RAW,"bf16_expanded":BF16,"staged_fp8":FP8,
        "last_direct_fp32_to_fp8":0x29,"last_staged_fp8":0x28,
        "reference":"diagnostic stock cast capture plus frozen whole-step cast characterization; not a full layer proof",
    })).unwrap()).unwrap();
    // Preserve honest evidence before testing adversarial variants.
    std::fs::write(output.join("HONEST_ACCEPTANCE.json"), serde_json::to_vec_pretty(&serde_json::json!({
        "accepted_from_serialized_proof":true,"proof_bytes":encoded.len(),
        "proof_sha256":hex(&Sha256::digest(&encoded)),"statement_sha256":hex(&Sha256::digest(&statement)),
        "prove_and_internal_verify_seconds":prove_and_internal_verify_seconds,"verify_seconds":verify_seconds,
        "altered_claim_tests_completed":false,"final_zk_security_signoff":false,
    })).unwrap()).unwrap();

    let external = Command::new(&executable)
        .args([&statement_path, &proof_path])
        .output()
        .unwrap();
    std::fs::write(output.join("independent-verifier.stdout"), &external.stdout).unwrap();
    std::fs::write(output.join("independent-verifier.stderr"), &external.stderr).unwrap();
    assert!(
        external.status.success(),
        "independent verifier: {}",
        String::from_utf8_lossy(&external.stderr)
    );
    let receipt: serde_json::Value = serde_json::from_slice(&external.stdout).unwrap();
    assert_eq!(receipt["accepted"], true);
    assert_eq!(receipt["private_tensor_words_read"], false);

    let mut rejected = Vec::new();
    let (program, groups) = conversion::approved(&s).unwrap();
    let context = conversion::context(&live.statement).unwrap();
    for role in 0..3 {
        // A real fresh commitment to different values, not a bit-flipped digest.
        let replacement =
            FreshCommitment::commit(&vec![B::from(17u64 + role as u64); RAW.len()]).unwrap();
        let mut bad = live.statement.clone();
        bad.roots[role] = replacement.public_root();
        assert!(conversion::verify(&bad, &decoded).is_err());
        rejected.push(format!(
            "genuine-different-{}-root-statement-binding",
            conversion::ROLES[role]
        ));
        // Keep ORIGINAL context to exercise the authenticated boundary join,
        // rather than claiming a context failure tested the join equations.
        assert_eq!(
            verifier::verify(&program, &groups, &bad.roots, &context, &decoded),
            Err(verifier::Error::Join)
        );
        rejected.push(format!(
            "genuine-different-{}-root-direct-join",
            conversion::ROLES[role]
        ));
    }
    let mut bad = live.statement.clone();
    bad.roots.swap(0, 1);
    assert!(conversion::verify(&bad, &decoded).is_err());
    rejected.push("swapped-input-bf16-roots".into());
    let mut bad = live.statement.clone();
    bad.scope.profile[0] ^= 1;
    assert_eq!(
        conversion::verify(&bad, &decoded),
        Err(conversion::Error::Profile)
    );
    rejected.push("unknown-numerical-profile".into());
    let bad_path = output.join("altered-profile.statement");
    std::fs::write(&bad_path, conversion::statement_to_bytes(&bad)).unwrap();
    let process = Command::new(&executable)
        .args([&bad_path, &proof_path])
        .output()
        .unwrap();
    assert!(!process.status.success());
    std::fs::write(
        output.join("altered-profile-verifier.stderr"),
        process.stderr,
    )
    .unwrap();
    rejected.push("independent-process-altered-profile".into());
    for label in ["run", "coordinate", "count"] {
        let mut bad = live.statement.clone();
        match label {
            "run" => bad.scope.run[0] ^= 1,
            "coordinate" => bad.scope.first_coordinate = 1,
            _ => bad.scope.count = 7,
        }
        assert!(conversion::verify(&bad, &decoded).is_err());
        rejected.push(format!("changed-{label}"));
    }
    let mut bad = live.statement.clone();
    bad.roots[0].commitment.hide = false;
    assert_eq!(
        conversion::verify(&bad, &decoded),
        Err(conversion::Error::Root)
    );
    rejected.push("nonhiding-endpoint".into());
    let mut bad = decoded.clone();
    assert!(bad.bytes.is_some());
    bad.bytes = None;
    assert!(conversion::verify(&live.statement, &bad).is_err());
    rejected.push("missing-private-byte-membership-proof".into());
    let mut bad = decoded.clone();
    bad.arithmetic.linear.masked_values[0] += zkml_reduction::goldilocks::Goldilocks2::one();
    assert!(conversion::verify(&live.statement, &bad).is_err());
    rejected.push("altered-masked-arithmetic-message".into());
    let mut bad = decoded.clone();
    bad.ports.commitment.root[0] ^= 1;
    assert!(conversion::verify(&live.statement, &bad).is_err());
    rejected.push("altered-authenticated-port-root".into());
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(conversion::proof_from_bytes(&trailing).is_err());
    rejected.push("proof-trailing-bytes".into());
    assert!(conversion::proof_from_bytes(&encoded[..encoded.len() - 1]).is_err());
    rejected.push("truncated-proof".into());

    let endpoint_openings = [
        live.master.openings_used(),
        live.bf16.openings_used(),
        live.fp8.openings_used(),
    ];
    assert_eq!(endpoint_openings, [1, 1, 1]);
    let witness_openings = live.argument.witness.witness.openings_used();
    let operand_openings = live.argument.witness.operands.openings_used();
    let port_openings = live.argument.ports.openings_used();
    for n in [witness_openings, operand_openings, port_openings] {
        assert!(n <= pcs::MAX_NATIVE_OPENINGS);
    }
    let result = serde_json::json!({
        "passed":true,"fixture_coordinates":RAW.len(),"proof_bytes":encoded.len(),
        "proof_sha256":hex(&Sha256::digest(&encoded)),"statement_bytes":statement.len(),
        "profile_sha256":hex(&conversion::CPU_PROFILE),
        "prove_and_internal_verify_seconds":prove_and_internal_verify_seconds,"verify_seconds":verify_seconds,
        "independent_process_receipt":receipt,"rejected_controls":rejected,
        "program":{"wires":program.wires,"linear_gates":program.linear.len(),"multiplication_gates":program.mul.len(),"byte_queries":program.byte_queries.len(),"sha256":hex(&program.digest())},
        "openings":{"external_endpoints":endpoint_openings,"witness":witness_openings,"operands":operand_openings,"ports":port_openings,"maximum_per_allocation":pcs::MAX_NATIVE_OPENINGS},
        "fixture_values_explicitly_declassified":true,
        "private_proof_backend":"masked typed SSA GKR, private wire/byte LogUp and fresh hiding native PCS",
        "full_layer_or_optimizer_proved":false,"gpu_equivalence_established":false,
        "privacy_security":"inherits conditional native PCS/masking/LogUp/Fiat-Shamir composition; no new aggregate theorem or external audit",
    });
    std::fs::write(
        output.join("RESULT.json"),
        serde_json::to_vec_pretty(&result).unwrap(),
    )
    .unwrap();
    println!("FP8_PRIVATE_CONVERSION {}", result);
}
