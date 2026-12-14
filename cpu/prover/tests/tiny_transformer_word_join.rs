//! Opt-in real retained-state native joint opening. Coordinate the proof slot.
use ark_ff::{One, Zero};
use std::time::Instant;
use zkml_proto::{
    adamw_native_private_pcs::FreshCommitment, goldilocks::Goldilocks as B,
    private_training::tiny_transformer_word_join as prover,
};
use zkml_reduction::private_training::tiny_transformer_word_join::{
    self as join, Pair, Plan, RootSlot, Statement,
};

#[test]
#[ignore = "real native PCS proof; run only in coordinated single proof slot"]
fn real_native_word_join_preserves_counters_and_rejects_context_root_pair_and_value_changes() {
    let plan = Plan {
        slots: vec![
            RootSlot {
                role: "parent".into(),
                words: 3,
            },
            RootSlot {
                role: "child-copy".into(),
                words: 3,
            },
        ],
        pairs: (0..3)
            .map(|index| Pair {
                left_slot: 0,
                left_index: index,
                right_slot: 1,
                right_index: index,
            })
            .collect(),
    };
    let values = [B::from(5u32), B::from(8u32), B::from(13u32)];
    let committing = Instant::now();
    let parent = FreshCommitment::commit(&values).unwrap();
    let child = FreshCommitment::commit(&values).unwrap();
    let committing_seconds = committing.elapsed().as_secs_f64();
    let expected = Statement::new(
        &plan,
        vec![parent.public_root(), child.public_root()],
        b"independently-approved-real-join".to_vec(),
    )
    .unwrap();
    let proving = Instant::now();
    let proof = prover::prove(&plan, &expected, &[&parent, &child]).unwrap();
    let proving_seconds = proving.elapsed().as_secs_f64();
    assert_eq!(parent.openings_used(), 1);
    assert_eq!(child.openings_used(), 1);
    let serialization = Instant::now();
    let bytes = join::proof_to_bytes(&proof);
    let serialization_seconds = serialization.elapsed().as_secs_f64();
    let verifying = Instant::now();
    let public_plan = join::plan_from_bytes(&join::plan_to_bytes(&plan)).unwrap();
    let public_expected =
        join::statement_from_bytes(&public_plan, &join::statement_to_bytes(&expected)).unwrap();
    let decoded = join::proof_from_bytes(&public_plan, &public_expected, &bytes).unwrap();
    join::verify(&public_plan, &public_expected, &decoded).unwrap();
    let decode_verification_seconds = verifying.elapsed().as_secs_f64();
    let mut changed = expected.clone();
    changed.context.push(0);
    assert!(join::verify(&plan, &changed, &decoded).is_err());
    let mut changed = expected.clone();
    changed.roots[1].commitment.root[0] ^= 1;
    assert!(join::verify(&plan, &changed, &decoded).is_err());
    let mut swapped = plan.clone();
    swapped.pairs[0].right_index = 1;
    let swapped_expected =
        Statement::new(&swapped, expected.roots.clone(), expected.context.clone()).unwrap();
    assert!(join::verify(&swapped, &swapped_expected, &decoded).is_err());
    let mut bad_values = values;
    bad_values[1] += B::one();
    let bad = FreshCommitment::commit(&bad_values).unwrap();
    let false_expected = Statement::new(
        &plan,
        vec![parent.public_root(), bad.public_root()],
        expected.context.clone(),
    )
    .unwrap();
    let rejecting = Instant::now();
    assert!(matches!(
        prover::prove(&plan, &false_expected, &[&parent, &bad]),
        Err(join::Error::Claim)
    ));
    let false_claim_seconds = rejecting.elapsed().as_secs_f64();
    assert_eq!(parent.openings_used(), 2);
    assert_eq!(bad.openings_used(), 1);
    assert!(join::check_values(&plan, &[&values, &bad_values]).is_err());
    assert!(!bytes.is_empty());
    assert!(values.iter().all(|v| !v.is_zero()));
    println!(
        "native word join bytes={} retained_parent_openings={} retained_child_openings={} false_claim_rejected=true",
        bytes.len(),
        parent.openings_used(),
        child.openings_used()
    );
    if let Some(path) = std::env::var_os("TINY_TRANSFORMER_WORD_JOIN_EVIDENCE") {
        use sha2::{Digest, Sha256};
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("word-join.proof"), &bytes).unwrap();
        std::fs::write(path.join("word-join.plan"), join::plan_to_bytes(&plan)).unwrap();
        std::fs::write(
            path.join("word-join.statement"),
            join::statement_to_bytes(&expected),
        )
        .unwrap();
        let digest = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let result = serde_json::json!({"scope":"real native2-root word-equality component only","accepted":true,"public_fixture_words":[5,8,13],"roots":2,"pairs":3,"variables_per_root":15,"queries":896,"opening_cap":5,"proof_bytes":bytes.len(),"proof_sha256":digest,"committing_seconds":committing_seconds,"proving_seconds_including_internal_verification":proving_seconds,"serialization_seconds":serialization_seconds,"independent_decode_verification_seconds":decode_verification_seconds,"coherent_false_claim_seconds":false_claim_seconds,"rejections":["changed context","changed root","changed ordered pair","coherent false equality native nonzero claim"],"retained_parent_openings_after_success_and_false_attempt":parent.openings_used(),"retained_child_openings":child.openings_used(),"retained_false_child_openings":bad.openings_used(),"whole_package_acceptance":false,"aggregate_privacy_or_security_theorem":false});
        std::fs::write(
            path.join("RESULT.json"),
            serde_json::to_vec_pretty(&result).unwrap(),
        )
        .unwrap();
    }
}
