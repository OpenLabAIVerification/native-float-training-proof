//! Genuine direct-SSA private argument fixtures, explicitly invoked one at a time.
//! The values a=2,b=3,c=4,d=5,y=26 are DECLASSIFIED test data. Accepted proofs
//! exercise the implementation; these fixtures are not a zero-knowledge theorem
//! or a claim of complete private training or stock GPU numerical agreement.
use super::argument as producer;
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use ark_ff::One;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    private_training::{argument as shared, arithmetic::Circuit},
};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn root_json(root: &Root) -> serde_json::Value {
    serde_json::json!({"variables":root.variables,"hide":root.commitment.hide,"root":hex(&root.commitment.root)})
}
fn fixture(with_bytes: bool) -> (Circuit, Vec<(String, Vec<usize>)>) {
    let mut c = Circuit::new();
    let inputs = [2u64, 3, 4, 5].map(|v| c.alloc(B::from(v)));
    let ab = c.alloc(B::from(6u64));
    let cd = c.alloc(B::from(20u64));
    c.assert_product(
        vec![(inputs[0], B::one())],
        vec![(inputs[1], B::one())],
        vec![(ab, B::one())],
    );
    c.assert_product(
        vec![(inputs[2], B::one())],
        vec![(inputs[3], B::one())],
        vec![(cd, B::one())],
    );
    let output = c.alloc(B::from(26u64));
    c.assert_zero(vec![(output, B::one()), (ab, -B::one()), (cd, -B::one())]);
    if with_bytes {
        c.program.byte_queries.push(output);
    }
    c.check().unwrap();
    (
        c,
        vec![
            ("private-toy-inputs".into(), inputs.to_vec()),
            ("private-toy-output".into(), vec![output]),
        ],
    )
}

fn run_case(with_bytes: bool) {
    let case = if with_bytes {
        "with-byte-queries"
    } else {
        "without-byte-queries"
    };
    let (circuit, groups) = fixture(with_bytes);
    let inputs =
        FreshCommitment::commit(&[B::from(2u64), B::from(3u64), B::from(4u64), B::from(5u64)])
            .unwrap();
    let output = FreshCommitment::commit(&[B::from(26u64)]).unwrap();
    let targets = vec![inputs.public_root(), output.public_root()];
    let context = format!("PRIVATE-TRAINING-DIRECT-SSA-DECLASSIFIED-TOY-v1/{case}").into_bytes();
    assert_eq!(shared::program_chunks(&circuit.program).unwrap().len(), 1);

    let start = Instant::now();
    let live = producer::prove(&circuit, &groups, &[&inputs, &output], &context).unwrap();
    // Producer includes its complete independent verifier before returning.
    let prove_and_internal_verify_seconds = start.elapsed().as_secs_f64();
    let encode = Instant::now();
    let encoded = shared::proof_to_bytes(&live.proof);
    let encode_seconds = encode.elapsed().as_secs_f64();
    let decode = Instant::now();
    let decoded = shared::proof_from_bytes(&encoded).unwrap();
    let decode_seconds = decode.elapsed().as_secs_f64();
    assert_eq!(
        shared::proof_to_bytes(&decoded),
        encoded,
        "noncanonical proof round trip"
    );
    let verify = Instant::now();
    shared::verify(&circuit.program, &groups, &targets, &context, &decoded).unwrap();
    let serialized_verification_seconds = verify.elapsed().as_secs_f64();
    assert!(decoded.extra.is_empty());
    assert_eq!(decoded.bytes.is_some(), with_bytes);
    assert_eq!(decoded.byte_queries.is_some(), with_bytes);
    assert_eq!(
        live.witness.witness.openings_used(),
        3,
        "ONE, arithmetic-read and port-read openings"
    );
    assert_eq!(
        live.witness.operands.openings_used(),
        3,
        "two kernels and one wire join"
    );
    assert_eq!(inputs.openings_used(), 1);
    assert_eq!(output.openings_used(), 1);
    assert_eq!(
        live.ports.openings_used(),
        2,
        "one port read and one equal-arity boundary join"
    );
    assert!(live.ports.openings_used() <= pcs::MAX_NATIVE_OPENINGS);

    let metadata = serde_json::json!({
        "schema":"private-training-direct-ssa-toy-v1", "fixture":case,
        "fixture_values_declassified":true,
        "equation":"y = a*b + c*d", "declassified_inputs":[2,3,4,5], "declassified_output":26,
        "with_byte_queries":with_bytes, "context_utf8":String::from_utf8(context.clone()).unwrap(),
        "program_sha256":hex(&circuit.program.digest()),
        "groups":groups.iter().zip(&targets).map(|((name,wires),root)|
            serde_json::json!({"role":name,"wires":wires,"root":root_json(root)})).collect::<Vec<_>>(),
        "external_boundary_roots_require_verifier_approval":true,
        "whole_training_provenance_verified":false,"stock_gpu_equivalence":false,
        "complete_zk_security_signoff":false,
    });
    let metadata_bytes = serde_json::to_vec_pretty(&metadata).unwrap();
    let artifact_directory: Option<PathBuf> = std::env::var_os("PRIVATE_GKR_COMPONENT_OUTPUT").map(|root| {
        let root=PathBuf::from(root); std::fs::create_dir_all(&root).unwrap();
        let directory=root.join(case);
        std::fs::create_dir(&directory).expect("fresh artifact case; never overwrite historical proof files");
        std::fs::write(directory.join("argument.proof"), &encoded).unwrap();
        std::fs::write(directory.join("statement.json"), &metadata_bytes).unwrap();
        std::fs::write(directory.join("HONEST_ACCEPTANCE.json"), serde_json::to_vec_pretty(&serde_json::json!({
            "accepted_from_serialized_proof":true,"proof_bytes":encoded.len(),
            "proof_sha256":hex(&Sha256::digest(&encoded)),
            "prove_and_internal_verify_seconds":prove_and_internal_verify_seconds,
            "serialized_verification_seconds":serialized_verification_seconds,
            "altered_claim_controls":"not yet completed when this honest evidence was written",
            "fixture_values_declassified":true,"complete_zk_security_signoff":false,
        })).unwrap()).unwrap();
        directory
    });

    let mut rejected = Vec::<&'static str>::new();
    let mut wrong = targets.clone();
    wrong[0].commitment.root[0] ^= 0x80;
    assert!(shared::verify(&circuit.program, &groups, &wrong, &context, &decoded).is_err());
    rejected.push("wrong-input-root");
    let mut wrong = targets.clone();
    wrong[1].commitment.root[0] ^= 0x80;
    assert!(shared::verify(&circuit.program, &groups, &wrong, &context, &decoded).is_err());
    rejected.push("wrong-output-root");
    let mut wrong_context = context.clone();
    wrong_context.push(0);
    assert!(
        shared::verify(
            &circuit.program,
            &groups,
            &targets,
            &wrong_context,
            &decoded
        )
        .is_err()
    );
    rejected.push("changed-context");
    let mut wrong_program = circuit.program.clone();
    wrong_program.mul[0].left = 0;
    assert!(wrong_program.shape_ok());
    assert!(shared::verify(&wrong_program, &groups, &targets, &context, &decoded).is_err());
    rejected.push("changed-arithmetic-program");
    {
        let mut bad = decoded.clone();
        bad.wire_reads.inverses.commitment.root[0] ^= 1;
        assert!(shared::verify(&circuit.program, &groups, &targets, &context, &bad).is_err());
        rejected.push("altered-wire-lookup-inverse-root");
    }
    {
        let mut bad = decoded.clone();
        bad.ports.commitment.root[0] ^= 1;
        assert!(shared::verify(&circuit.program, &groups, &targets, &context, &bad).is_err());
        rejected.push("altered-port-root");
    }
    {
        let mut bad = decoded.clone();
        bad.arithmetic.linear.masked_values[0] += E::one();
        assert!(shared::verify(&circuit.program, &groups, &targets, &context, &bad).is_err());
        rejected.push("altered-masked-arithmetic-message");
    }
    {
        let mut bad = decoded.clone();
        bad.joins[0].responses[0].mask_root[0] ^= 1;
        assert!(shared::verify(&circuit.program, &groups, &targets, &context, &bad).is_err());
        rejected.push("altered-boundary-join");
    }
    {
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(shared::proof_from_bytes(&trailing).is_err());
        rejected.push("trailing-proof-byte");
    }
    assert!(shared::proof_from_bytes(&encoded[..encoded.len() - 1]).is_err());
    rejected.push("truncated-proof");
    if with_bytes {
        {
            let mut bad = decoded.clone();
            bad.byte_queries.as_mut().unwrap().commitment.root[0] ^= 1;
            assert!(shared::verify(&circuit.program, &groups, &targets, &context, &bad).is_err());
            rejected.push("altered-byte-query-root");
        }
        {
            let mut bad = decoded.clone();
            bad.bytes = None;
            assert!(shared::verify(&circuit.program, &groups, &targets, &context, &bad).is_err());
            rejected.push("missing-byte-lookup-proof");
        }
        {
            let mut bad = decoded.clone();
            bad.byte_queries = None;
            assert!(shared::verify(&circuit.program, &groups, &targets, &context, &bad).is_err());
            rejected.push("missing-byte-query-root");
        }
        {
            let mut bad = decoded.clone();
            bad.bytes.as_mut().unwrap().inverses.commitment.root[0] ^= 1;
            assert!(shared::verify(&circuit.program, &groups, &targets, &context, &bad).is_err());
            rejected.push("altered-byte-lookup-inverse-root");
        }
    }
    let report = serde_json::json!({
        "fixture":case,"fixture_values_declassified":true,"equation":"26 = 2*3 + 4*5",
        "accepted_from_serialized_proof":true,"canonical_codec_roundtrip":true,
        "arithmetic_chunks":1,"linear_gates":circuit.program.linear.len(),
        "multiplication_gates":circuit.program.mul.len(),"wires":circuit.witness.len(),
        "byte_queries":circuit.program.byte_queries.len(),"private_tensor_boundaries":targets.len(),
        "prove_and_internal_verify_seconds":prove_and_internal_verify_seconds,
        "encode_seconds":encode_seconds,"decode_seconds":decode_seconds,
        "serialized_verification_seconds":serialized_verification_seconds,
        "proof_bytes":encoded.len(),"proof_sha256":hex(&Sha256::digest(&encoded)),
        "statement_bytes":metadata_bytes.len(),"statement_sha256":hex(&Sha256::digest(&metadata_bytes)),
        "witness_openings":live.witness.witness.openings_used(),
        "operand_openings":live.witness.operands.openings_used(),
        "port_openings":live.ports.openings_used(),
        "source_openings":{"inputs":inputs.openings_used(),"output":output.openings_used()},
        "altered_claim_controls_rejected":rejected.len(),"rejection_controls":rejected,
        "r1cs_prover_or_verifier_invoked":false,"whole_training_provenance_verified":false,
        "stock_gpu_equivalence":false,"complete_zk_security_signoff":false,
        "security_status":"conditional native PCS, masked sumcheck/LogUp and fresh-root/ROM composition; tests are not a cryptographic security theorem",
    });
    if let Some(directory) = artifact_directory {
        std::fs::write(
            directory.join("RESULT.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }
    println!("private_gkr_component {report}");
}

#[test]
#[ignore = "genuine private GKR/LogUp proof; run exact test alone, max4workers; optional PRIVATE_GKR_COMPONENT_OUTPUT"]
fn private_gkr_toy_without_byte_queries() {
    run_case(false);
}

#[test]
#[ignore = "genuine private GKR/LogUp proof including byte membership; run exact test alone, max4workers; optional PRIVATE_GKR_COMPONENT_OUTPUT"]
fn private_gkr_toy_with_byte_queries() {
    run_case(true);
}
