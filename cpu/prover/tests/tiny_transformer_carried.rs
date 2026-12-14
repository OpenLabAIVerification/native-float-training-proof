//! Genuine checkpoint-opening tests; these never replace complete-chain runs.
#[path = "../examples/tiny_transformer_stream/carried_fixture.rs"]
mod fixture;
use sha2::{Digest, Sha256};
use std::{path::Path, time::Instant};
use zkml_proto::{
    adamw_native_private_pcs::FreshCommitment, goldilocks::Goldilocks as B,
    private_training::tiny_transformer_word_join as prover,
};
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    hash_pcs::LigeroCommitment,
    private_training::{
        tiny_transformer::{self as tiny, ExecutionStep, Role},
        tiny_transformer_layout as layout, tiny_transformer_model_graph as model,
        tiny_transformer_package::{self as package, carried},
        tiny_transformer_word_join as join,
    },
};
fn role(r: Role) -> usize {
    tiny::role_specs().iter().position(|s| s.role == r).unwrap()
}
fn synthetic(id: usize) -> Root {
    let mut d = [0xa5; 32];
    d[..8].copy_from_slice(&(id as u64 + 1).to_le_bytes());
    Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding(d, true),
    }
}
#[test]
#[ignore = "real native 28-root checkpoint proof; coordinate the proof slot"]
fn genuine_full_checkpoint_opening_rejects_stale_moments_weights_scales_keys_and_context() {
    zkml_proto::runtime::init_rayon_pool();
    let native = std::env::var_os("TINY_TRANSFORMER_CARRIED_NATIVE_ROOT").expect("native fixtures");
    let fixture_root = Path::new(&native).join("repeated-token");
    let first = fixture::load_step(&fixture_root, ExecutionStep::Fresh).unwrap();
    let second = fixture::load_step(&fixture_root, ExecutionStep::CarriedSecond).unwrap();
    let plan = carried::carry_plan().unwrap();
    let mut states = Vec::new();
    for (old, new) in carried::state_pairs() {
        assert_eq!(first[role(old)], second[role(new)]);
        for words in [&first[role(old)], &second[role(new)]] {
            states.push(
                FreshCommitment::commit(&words.iter().copied().map(B::from).collect::<Vec<_>>())
                    .unwrap(),
            );
        }
    }
    let recipes = [
        model::recipe().unwrap(),
        model::recipe_for(ExecutionStep::CarriedSecond).unwrap(),
    ];
    let layouts = recipes.each_ref().map(|r| layout::plan(r).unwrap());
    let plans = layouts
        .each_ref()
        .map(|l| package::Plan::from_layout(l).unwrap());
    let mut roots: [Vec<Root>; 2] =
        std::array::from_fn(|step| (0..35).map(|i| synthetic(step * 1000 + i)).collect());
    for (i, (old, new)) in carried::state_pairs().into_iter().enumerate() {
        roots[0][role(old)] = states[2 * i].public_root();
        roots[1][role(new)] = states[2 * i + 1].public_root();
    }
    let statements = [
        tiny::statement_for_step_with_roots(ExecutionStep::Fresh, [0x77; 32], &roots[0]).unwrap(),
        tiny::statement_for_step_with_roots(ExecutionStep::CarriedSecond, [0x77; 32], &roots[1])
            .unwrap(),
    ];
    let headers = std::array::from_fn(|step| {
        package::Header::new(
            &statements[step],
            &plans[step],
            (0..plans[step].helpers.len())
                .map(|i| synthetic(3000 + step * 1000 + i))
                .collect(),
        )
        .unwrap()
    });
    let expected = carried::carry_statement(&headers).unwrap();
    let references = states.iter().collect::<Vec<_>>();
    let started = Instant::now();
    let proof = prover::prove(&plan, &expected, &references).unwrap();
    let proving_seconds = started.elapsed().as_secs_f64();
    assert!(states.iter().all(|s| s.openings_used() == 1));
    let encoded = join::proof_to_bytes(&proof);
    let proof_bytes = encoded.len();
    let hash = Sha256::digest(&encoded)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let decoded = join::proof_from_bytes(&plan, &expected, &encoded).unwrap();
    drop(encoded);
    let started = Instant::now();
    join::verify(&plan, &expected, &decoded).unwrap();
    let verification_seconds = started.elapsed().as_secs_f64();
    let mut rejected = Vec::new();
    // Genuine alternative commitments, preserving the original accepted proof.
    // Each substitution also changes the context through the entire second header.
    for (_, changed_role) in carried::state_pairs() {
        let mut alternate_words = first[role(changed_role)].clone();
        if changed_role == Role::InitialLearningRate {
            alternate_words[0] ^= 1;
        }
        assert_ne!(alternate_words, second[role(changed_role)]);
        let alternate = FreshCommitment::commit(
            &alternate_words
                .iter()
                .copied()
                .map(B::from)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut altered = headers.clone();
        let root = alternate.public_root();
        altered[1].statement.boundaries[role(changed_role)]
            .root
            .root = root.commitment.root;
        let altered_st = carried::carry_statement(&altered).unwrap();
        assert!(
            join::verify(&plan, &altered_st, &decoded).is_err(),
            "{changed_role:?}"
        );
        rejected.push(format!("{changed_role:?}"));
    }
    let mut changed_context = expected.clone();
    changed_context.context.push(0);
    assert!(join::verify(&plan, &changed_context, &decoded).is_err());
    // Try to actually prove a false complete join with a reset first moment.
    // The same first-output allocations retain their already-spent opening counts.
    let slot = 3;
    assert_eq!(carried::state_pairs()[1].1, Role::InitialAdamM);
    let reset = FreshCommitment::commit(&vec![B::from(0u32); 792]).unwrap();
    let mut false_st = expected.clone();
    false_st.roots[slot] = reset.public_root();
    let mut false_states = references;
    false_states[slot] = &reset;
    assert!(matches!(
        prover::prove(&plan, &false_st, &false_states),
        Err(join::Error::Claim)
    ));
    assert_eq!(states[2].openings_used(), 2);
    assert_eq!(reset.openings_used(), 1);
    println!(
        "{}",
        serde_json::json!({"genuine_checkpoint_opening_verified":true,"complete_chain_verified":false,"handoff_pairs":26982,"handoff_roots":28,"proof_bytes":proof_bytes,"proof_sha256":hash,"proving_seconds":proving_seconds,"verification_seconds":verification_seconds,"genuine_root_substitutions_rejected":rejected,"false_reset_moment_proving_rejected":true,"retained_counter":states[2].openings_used()})
    );
}
