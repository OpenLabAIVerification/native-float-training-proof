//! Explicitly invoked, serial, saved direct-SSA AdamW development fixtures.
//! These prove a standalone two-update optimizer relation, not training
//! provenance. No legacy arithmetic compiler or relation is called here.
use crate::adamw_committed_recipe::{CommittedRecipe, development_learning_rate_policy_for_test};
use crate::adamw_ssa_handoff as prover;
use ark_ff::PrimeField;
use sha2::{Digest, Sha256};
use std::{path::Path, time::Instant};
use zkml_reduction::{
    adamw_logup_gkr as bytes, adamw_pcs_wire,
    adamw_ssa::{
        AdamwInput,
        native_optimizer::{NativeOptimizerCircuit, UpdatedProxyKind, compile_native_optimizer},
        private_recipe::{LogicalTensorChunk, Recipe, recipe_commitment},
    },
    adamw_ssa_gkr as kernels, adamw_ssa_handoff as shared, adamw_ssa_layout as layout,
    adamw_wire_logup as wiring,
};
fn recipe() -> Recipe {
    Recipe {
        beta1: 0x3f666666,
        beta2: 0x3f733333,
        epsilon: 0x322bcc77,
        weight_decay: 0x3c23d70a,
        learning_rates: [0x3a83126f, 0x3a03126f],
    }
}
fn compile_deterministic_control_for_test(
    kind: UpdatedProxyKind,
    nonce: [u8; 32],
) -> NativeOptimizerCircuit {
    let r = recipe();
    let (run, profile) = ([2; 32], [3; 32]);
    compile_native_optimizer(
        &AdamwInput {
            weights: vec![0x2b000000],
            gradients: [vec![0], vec![0]],
        },
        &[vec![0], vec![0]],
        &r,
        nonce,
        run,
        profile,
        recipe_commitment(&r, nonce, run, profile),
        LogicalTensorChunk::full(1),
        kind,
        &development_learning_rate_policy_for_test(),
    )
    .unwrap()
}
fn hex(v: &[u8]) -> String {
    v.iter().map(|b| format!("{b:02x}")).collect()
}
fn root_json(r: &zkml_reduction::adamw_native_private_pcs::Root) -> serde_json::Value {
    serde_json::json!({"variables":r.variables,"hide":r.commitment.hide,"root":hex(&r.commitment.root)})
}
#[test]
fn ssa_component_fixture_uses_exact_raw_masters_and_fifteen_boundaries() {
    for kind in [UpdatedProxyKind::RepoFp8, UpdatedProxyKind::GainF20Rne] {
        let c = compile_deterministic_control_for_test(kind, [7; 32]);
        c.compiled.circuit.check().unwrap();
        assert_eq!(c.groups.len(), 15);
        let values = &c.compiled.circuit.witness;
        let raw = |i: usize| values[c.groups[i].wires[0]].into_bigint().0[0] as u32;
        assert_eq!(raw(4), 0x2b000000);
        assert_eq!(raw(7), 0x2affff58);
        assert_eq!(raw(8), 0x2affff04);
        assert_eq!(c.groups[13].role, "proxy-w0");
        assert_eq!(c.groups[14].role, "range-bytes");
        assert_eq!(c.groups[14].wires, c.compiled.circuit.program.byte_queries);
        let dummy = compile_native_optimizer(
            &AdamwInput {
                weights: vec![0x3f800000],
                gradients: [vec![0], vec![0]],
            },
            &[vec![0], vec![0]],
            &Recipe {
                beta1: 0x3f000000,
                beta2: 0x3f000000,
                epsilon: 0x3a800000,
                weight_decay: 0,
                learning_rates: [0x3a800000; 2],
            },
            [0; 32],
            [2; 32],
            [3; 32],
            c.compiled.recipe_commitment,
            LogicalTensorChunk::full(1),
            kind,
            &development_learning_rate_policy_for_test(),
        )
        .unwrap();
        assert_eq!(
            c.compiled.circuit.program.digest(),
            dummy.compiled.circuit.program.digest(),
            "independent CLI template changed with private inputs/recipe"
        );
        let approved: Vec<_> = c
            .groups
            .iter()
            .map(|g| (g.role.to_string(), g.wires.clone()))
            .collect();
        let l = layout::plan(values.len(), &approved).unwrap();
        let mut bad = l.clone();
        bad.slots.swap(4, 13);
        assert!(layout::validate(&bad).is_err());
    }
}
fn run_case(kind: UpdatedProxyKind, label: &str) {
    let recipe = CommittedRecipe::fresh(
        recipe(),
        [2; 32],
        [3; 32],
        development_learning_rate_policy_for_test(),
    )
    .expect("OS recipe nonce; no deterministic fallback");
    let input = AdamwInput {
        weights: vec![0x2b000000],
        gradients: [vec![0], vec![0]],
    };
    let prepared = recipe
        .prepare(
            label,
            &input,
            &[vec![0], vec![0]],
            LogicalTensorChunk::full(1),
            kind,
        )
        .unwrap();
    // Private witness inspection is deliberately available only to unit tests.
    let c = prepared.compiled_for_test().clone();
    let states = prepared.commit_boundaries().unwrap();
    let started = Instant::now();
    let live = prover::prove(prepared, states).unwrap();
    let prove_seconds = started.elapsed().as_secs_f64();
    let p = &live.proof;
    let packet = &p.packet;
    let program = &c.compiled.circuit.program;
    let mut saved = vec![
        (
            "statement.bin",
            kernels::statement_to_bytes(&packet.statement),
        ),
        ("arithmetic.bin", kernels::to_bytes(&packet.arithmetic)),
        ("wire_reads.bin", wiring::to_bytes(&packet.wire_reads)),
        ("port_reads.bin", wiring::to_bytes(&packet.port_reads)),
        ("join.bin", adamw_pcs_wire::joint_to_bytes(&packet.join)),
        ("bytes.bin", bytes::to_bytes(&packet.bytes)),
    ];
    // All seven composition components are saved: six binary packets above
    // and the separate ports commitment in public metadata.
    // Arithmetic has two separately verified gate families in one packet.
    let st = kernels::statement_from_bytes(program, &saved[0].1).unwrap();
    let arithmetic = kernels::from_bytes(program, &saved[1].1).unwrap();
    let wire_reads = wiring::from_bytes(&saved[2].1).unwrap();
    let port_reads = wiring::from_bytes(&saved[3].1).unwrap();
    let join =
        adamw_pcs_wire::joint_from_bytes(&saved[4].1, layout::joint_root_count(&p.layout)).unwrap();
    let byte_proof = bytes::from_bytes(&saved[5].1).unwrap();
    let mut decoded = shared::Proof {
        statement: st,
        arithmetic,
        ports: packet.ports.clone(),
        wire_reads,
        port_reads,
        join,
        bytes: byte_proof,
    };
    let verified = Instant::now();
    shared::verify_adamw(&p.policy, &p.targets, &decoded).unwrap();
    let verify_seconds = verified.elapsed().as_secs_f64();
    let mut bad_policy = p.policy.clone();
    bad_policy.run[0] ^= 1;
    assert!(shared::verify_adamw(&bad_policy, &p.targets, &decoded).is_err());
    let mut bad_statement = decoded.statement.clone();
    bad_statement.shape_sha256[0] ^= 1;
    assert!(p.policy.preflight_statement(&bad_statement).is_err());
    for index in [4, 13, 14] {
        let mut bad = p.targets.clone();
        bad[index].commitment.root[0] ^= 1;
        assert!(
            shared::verify_join(&p.layout, &bad, &decoded).is_err(),
            "altered boundary {index}"
        );
    }
    decoded.ports.commitment.root[0] ^= 1;
    assert!(shared::verify_join(&p.layout, &p.targets, &decoded).is_err());
    decoded.ports.commitment.root[0] ^= 1;
    saved[0].1.push(0);
    assert!(kernels::statement_from_bytes(program, &saved[0].1).is_err());
    saved[0].1.pop();
    saved[4].1.push(0);
    assert!(
        adamw_pcs_wire::joint_from_bytes(&saved[4].1, layout::joint_root_count(&p.layout)).is_err()
    );
    saved[4].1.pop();
    let report = serde_json::json!({
        "case":label,"parameters":1,"updates":2,"boundary_groups":15,
        "linear_gates":program.linear.len(),"multiplication_gates":program.mul.len(),"wires":program.wires,"byte_queries":program.byte_queries.len(),
        "prove_seconds":prove_seconds,"serialized_verification_seconds":verify_seconds,
        "accepted_from_serialized_proofs":true,"exact_known_two_update_fp32_words":true,
        "altered_context_rejected":true,"altered_program_identity_rejected":true,"altered_boundary_roots_rejected":3,"altered_ports_rejected":true,"trailing_bytes_rejected":true,
        "native_typed_ssa":true,"r1cs_used":false,"all_fifteen_boundary_groups_verified":true,
        "training_provenance_verified":false,"stock_gpu_equivalence_verified":false,
        "privacy_status":"conditional native PCS/masked-sumcheck/ROM composition; complete external cryptographic sign-off remains open",
        "packets":saved.iter().map(|(name,data)|serde_json::json!({"file":name,"bytes":data.len(),"sha256":hex(&Sha256::digest(data))})).collect::<Vec<_>>()
    });
    drop(saved);
    if let Some(directory) = std::env::var_os("SSA_ADAMW_ARTIFACT_DIR") {
        save_fixture(&Path::new(&directory).join(label), label, p, &report);
    }
    println!("ssa_adamw_component {report}");
}
/// Save only public commitments/proofs and descriptive evidence. The caller
/// supplies the expected parameter identity and approved public scope. No
/// witness, recipe or nonce is exported; never overwrite historical evidence.
pub(crate) fn save_fixture(
    path: &Path,
    label: &str,
    p: &prover::NativeOptimizerProof,
    report: &serde_json::Value,
) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::create_dir(path)
        .expect("new artifact case directory; never overwrite historical evidence");
    let packet = &p.packet;
    let policy = &p.policy;
    // Serialize sequentially so saving does not retain another complete copy.
    let write = |name: &str, data: Vec<u8>| std::fs::write(path.join(name), data).unwrap();
    write(
        "statement.bin",
        kernels::statement_to_bytes(&packet.statement),
    );
    write("arithmetic.bin", kernels::to_bytes(&packet.arithmetic));
    write("wire_reads.bin", wiring::to_bytes(&packet.wire_reads));
    write("port_reads.bin", wiring::to_bytes(&packet.port_reads));
    write("join.bin", adamw_pcs_wire::joint_to_bytes(&packet.join));
    write("bytes.bin", bytes::to_bytes(&packet.bytes));
    let public = serde_json::json!({
        "schema":"ssa-adamw-component-v2","case":label,"parameter":policy.parameter,
        "parameters":policy.local_len,"updates":2,"logical_tensor_len":policy.chunk.logical_tensor_len,
        "global_offset":policy.chunk.global_offset,"local_len":policy.local_len,
        "run":hex(&policy.run),"profile":hex(&policy.profile),"recipe_commitment":hex(&policy.recipe_commitment),
        "learning_rate_bounds":policy.lr_policy.bounds(),
        "learning_rate_policy_sha256":hex(&policy.lr_policy.digest()),
        "ports":root_json(&packet.ports),
        "targets":p.layout.slots.iter().zip(&p.targets).map(|(g,r)|{let mut v=root_json(r);v["role"]=serde_json::Value::String(g.role.clone());v}).collect::<Vec<_>>()
    });
    std::fs::write(
        path.join("metadata.json"),
        serde_json::to_vec_pretty(&public).unwrap(),
    )
    .unwrap();
    // This separate explicit input is supplied to the verifier by the test
    // runner. The verifier must not adopt policy from the proof's own metadata.
    let approved_policy = serde_json::json!({
        "schema":"adamw-learning-rate-policy-v1",
        "learning_rate_bounds":policy.lr_policy.bounds(),
        "purpose":"DEVELOPMENT FIXTURE ONLY: provisional CPU test interval; not an agreed GPU run policy"
    });
    std::fs::write(
        path.join("approved-learning-rate-policy.json"),
        serde_json::to_vec_pretty(&approved_policy).unwrap(),
    )
    .unwrap();
    std::fs::write(
        path.join("RESULT.json"),
        serde_json::to_vec_pretty(report).unwrap(),
    )
    .unwrap();
}
#[test]
#[ignore = "large native proof; run one case at a time, max4threads; optional SSA_ADAMW_ARTIFACT_DIR"]
fn ssa_component_matrix_saved_roundtrip() {
    run_case(UpdatedProxyKind::RepoFp8, "matrix-fp8");
}
#[test]
#[ignore = "large native proof; run one case at a time, max4threads; optional SSA_ADAMW_ARTIFACT_DIR"]
fn ssa_component_gain_saved_roundtrip() {
    run_case(UpdatedProxyKind::GainF20Rne, "gain-f20");
}
