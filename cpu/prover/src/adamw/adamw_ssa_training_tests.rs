//! Actual original training handoff exercised with the R1CS-free optimizer.
use crate::adamw_committed_recipe::{CommittedRecipe, development_learning_rate_policy_for_test};
use crate::adamw_native_private_pcs::{self as pp, FreshCommitment};
use crate::adamw_native_training::{actual_original_driver::*, *};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2};
use crate::hash_pcs::LigeroPcs;
use crate::shard_bind::TokenOpening;
use crate::transcript::Transcript;
use ark_ff::{One, PrimeField, Zero};
use zkml_reduction::adamw_native_private_pcs::{self as pcs, Root};
fn coordinate_point(root: &Root, index: usize) -> Vec<E> {
    (0..root.variables)
        .map(|i| {
            if (index >> i) & 1 == 1 {
                E::one()
            } else {
                E::zero()
            }
        })
        .collect()
}
fn coordinate_join(
    pairs: &[(&FreshCommitment, &FreshCommitment, usize)],
    context: &[u8],
) -> pcs::Proof {
    fn seed(pairs: &[(&FreshCommitment, &FreshCommitment, usize)], context: &[u8]) -> Transcript {
        let mut t = Transcript::new(b"OP3-NATIVE-ACTUAL-TRAINING-ADAMW-COORDINATE-v1");
        t.absorb_bytes(&(context.len() as u64).to_le_bytes());
        t.absorb_bytes(context);
        t.absorb_bytes(&(pairs.len() as u64).to_le_bytes());
        for (local, full, index) in pairs {
            t.absorb_bytes(&(*index as u64).to_le_bytes());
            for r in [local.public_root(), full.public_root()] {
                t.absorb_bytes(&(r.variables as u64).to_le_bytes());
                t.absorb_bytes(&[u8::from(r.commitment.hide)]);
                t.absorb_bytes(&r.commitment.root);
            }
        }
        t
    }
    let mut pt = seed(pairs, context);
    let mut vt = seed(pairs, context);
    let k = loop {
        let x = challenge_goldilocks2(&mut pt);
        if !x.is_zero() {
            break x;
        }
    };
    let vk = loop {
        let x = challenge_goldilocks2(&mut vt);
        if !x.is_zero() {
            break x;
        }
    };
    assert_eq!(k, vk);
    let mut power = E::one();
    let mut states = vec![];
    let mut rs = vec![];
    let mut fs = vec![];
    for (local, full, index) in pairs {
        for (s, idx, scale) in [(*local, 0usize, power), (*full, *index, -power)] {
            let r = s.public_root();
            let mut f = pcs::mle_functional(&r, &coordinate_point(&r, idx)).unwrap();
            for x in &mut f.column {
                *x *= scale;
            }
            states.push(s);
            rs.push(r);
            fs.push(f);
        }
        power *= k;
    }
    let (value, proof) = pp::prove(&states, &fs, context, &mut pt).unwrap();
    assert!(value.is_zero());
    pcs::verify(&rs, &fs, E::zero(), context, &proof, &mut vt).unwrap();
    proof
}

#[test]
#[ignore = "complete original training and R1CS-free optimizer, run alone"]
fn complete_ssa_training_adamw_next_step() {
    use zkml_reduction::adamw_ssa::native_optimizer::binary32_to_gradient_f20;
    use zkml_reduction::adamw_ssa::{
        AdamwInput,
        native_numeric::decode_public_dyadic,
        native_optimizer::UpdatedProxyKind,
        private_recipe::{LogicalTensorChunk, Recipe, execute_private_recipe_chunk},
    };
    // Raw optimizer master is deliberately outside the old F40 grid. The
    // original producer consumes only its independently proved FP8 shadow.
    let previous = Fixture::initial();
    let (role, index) = (0usize, 0usize);
    let weight = 0x3300_0001u32;
    assert_ne!(
        ((f32::from_bits(weight) as f64) * (1u64 << 40) as f64).fract(),
        0.0
    );
    let proxy = |raw| {
        B::from(
            zkml_reduction::adamw_ssa::private_updated_shadow::updated_fp8_shadow(raw)
                .unwrap()
                .field_word,
        )
    };
    let mut initial_carriers = previous.wides.clone();
    initial_carriers[role][index] = proxy(weight);
    let f0 = Fixture::from_wides(&previous, initial_carriers, 0);
    let prepared0 = prepare(&f0);
    let g1 = decode_public_dyadic(prepared0.gradients[role][index].into_bigint().0[0], 20)
        .unwrap()
        .fp32_bits;
    binary32_to_gradient_f20(g1).expect("actual first gradient outside exact F20 domain");
    let zero_gradient = g1 & 0x7fff_ffff == 0;
    let recipe = Recipe {
        beta1: 0x3f666666,
        beta2: 0x3f733333,
        epsilon: 0x322bcc77,
        weight_decay: 0x3c23d70a,
        learning_rates: [0x3a83126f, 0x3a03126f],
    };
    let chunk = LogicalTensorChunk {
        logical_tensor_len: f0.wides[role].len(),
        global_offset: index,
    };
    let provisional = AdamwInput {
        weights: vec![weight],
        gradients: [vec![g1], vec![0]],
    };
    let out = execute_private_recipe_chunk(&provisional, &recipe, chunk).unwrap();
    let mut wides1 = f0.wides.clone();
    wides1[role][index] = proxy(out[0]);
    let f1 = Fixture::from_wides(&f0, wides1, 1);
    let prepared1 = prepare(&f1);
    let g2 = decode_public_dyadic(prepared1.gradients[role][index].into_bigint().0[0], 20)
        .unwrap()
        .fp32_bits;
    binary32_to_gradient_f20(g2).expect("actual second gradient outside exact F20 domain");
    let input = AdamwInput {
        weights: vec![weight],
        gradients: [vec![g1], vec![g2]],
    };
    let outputs = execute_private_recipe_chunk(&input, &recipe, chunk).unwrap();
    assert_eq!(out[0], outputs[0]);
    assert_ne!(weight, outputs[0]);
    let mut wides2 = f1.wides.clone();
    wides2[role][index] = proxy(outputs[3]);
    let sources = [
        vec![prepared0.gradients[role][index].into_bigint().0[0]],
        vec![prepared1.gradients[role][index].into_bigint().0[0]],
    ];
    let run = [2; 32];
    let profile = [3; 32];
    let recipe = CommittedRecipe::fresh(
        recipe,
        run,
        profile,
        development_learning_rate_policy_for_test(),
    )
    .expect("OS recipe nonce; entropy failure aborts");
    let digest = recipe.digest();
    let sealed = recipe
        .prepare(
            MATRIX_ROLES[role],
            &input,
            &sources,
            chunk,
            UpdatedProxyKind::RepoFp8,
        )
        .unwrap();
    let context = sealed.policy().context().unwrap();
    // Test-only snapshot, never returned by the normal production prover.
    let compiled = sealed.compiled_for_test().clone();
    let roles: Vec<_> = compiled.groups.iter().map(|g| g.role).collect();
    let idx = |r: &str| roles.iter().position(|x| *x == r).unwrap();
    let localroots = sealed.commit_boundaries().unwrap();
    let expected_initial_raw = localroots[4].public_root();
    let ws0 = roots(&f0.wides);
    let gs0 = roots(&prepared0.gradients);
    let ws1 = roots(&f1.wides);
    let gs1 = roots(&prepared1.gradients);
    let final_tensor = FreshCommitment::commit(&wides2[role]).unwrap();
    let mut binding0 = binding_for(&f0, &ws0, &gs0);
    binding0.context = context.clone();
    binding0.weight_boundary = WeightBoundary::ExecutionProxyCarrier;
    binding0.initial_raw_masters = vec![expected_initial_raw.clone()];
    let mut binding1 = binding_for(&f1, &ws1, &gs1);
    binding1.context = context.clone();
    binding1.weight_boundary = WeightBoundary::ExecutionProxyCarrier;
    binding1.initial_raw_masters = vec![expected_initial_raw.clone()];
    let start = std::time::Instant::now();
    let mut live = crate::adamw_ssa_handoff::prove(sealed, localroots)
        .expect("native private AdamW and all15 boundary roles");
    let p = &live.proof;
    zkml_reduction::adamw_ssa_handoff::verify_adamw(&p.policy, &p.targets, &p.packet)
        .expect("complete canonical SSA AdamW verifier");
    let wrefs0: Vec<_> = ws0.iter().collect();
    let grefs0: Vec<_> = gs0.iter().collect();
    let training0 = produce(&f0, prepared0, &binding0, &wrefs0, &grefs0);
    verify_run(&f0, &training0, &binding0).unwrap();
    let wrefs1: Vec<_> = ws1.iter().collect();
    let grefs1: Vec<_> = gs1.iter().collect();
    let training1 = produce(&f1, prepared1, &binding1, &wrefs1, &grefs1);
    verify_run(&f1, &training1, &binding1).unwrap();
    let coordinate_proof = coordinate_join(
        &[
            (&live.boundaries[idx("proxy-w0")], &ws0[role], index),
            (
                &live.boundaries[idx("source-gradient1-f20")],
                &gs0[role],
                index,
            ),
            (
                &live.boundaries[idx("source-gradient2-f20")],
                &gs1[role],
                index,
            ),
            (&live.boundaries[idx("proxy-w1")], &ws1[role], index),
            (&live.boundaries[idx("proxy-w2")], &final_tensor, index),
        ],
        &context,
    );
    use crate::adamw_ssa_training_chain::{
        self as chain, ApprovedSelection, OptimizerRef, TrainingRef,
    };
    let scope = ApprovedSelection {
        parameter_index: role,
        coordinate: index,
        profile,
        run,
        recipe_commitment: digest,
        lr_policy: development_learning_rate_policy_for_test(),
    };
    let [first_transition, second_transition] = chain::sparse_statements(
        &scope,
        &binding0,
        &binding1,
        &p.targets,
        &final_tensor.public_root(),
    )
    .unwrap();
    let first_freeze = crate::adamw_native_sparse_update::prove(
        &first_transition,
        &wrefs0,
        &wrefs1,
        &live.boundaries[idx("proxy-w0")],
        &live.boundaries[idx("proxy-w1")],
    )
    .unwrap();
    let second_freeze = crate::adamw_native_sparse_update::prove(
        &second_transition,
        &[&ws1[role]],
        &[&final_tensor],
        &live.boundaries[idx("proxy-w1")],
        &live.boundaries[idx("proxy-w2")],
    )
    .unwrap();
    // Replay the original training proofs from their saved canonical bytes.
    let mut training0 = training0;
    let mut training1 = training1;
    training0.proof.training = crate::train_wire::train_proof_from_bytes(
        &crate::train_wire::train_proof_to_bytes(&training0.proof.training),
    )
    .unwrap();
    training1.proof.training = crate::train_wire::train_proof_from_bytes(
        &crate::train_wire::train_proof_to_bytes(&training1.proof.training),
    )
    .unwrap();
    let fs0 = training0.spec.forward().unwrap();
    let sp0 = training0.spec.derivative().unwrap();
    let fs1 = training1.spec.forward().unwrap();
    let sp1 = training1.spec.derivative().unwrap();
    let public0 = public(
        &f0,
        &training0.fwd,
        &training0.hb,
        &training0.derivatives,
        &training0.leaves,
        &*fs0,
        &*sp0,
    );
    let public1 = public(
        &f1,
        &training1.fwd,
        &training1.hb,
        &training1.derivatives,
        &training1.leaves,
        &*fs1,
        &*sp1,
    );
    let tokens0 = TokenOpening::new(&f0.ids, [0x5a; 32]);
    let tokens1 = TokenOpening::new(&f1.ids, [0x5a; 32]);
    let composed = |scope: &ApprovedSelection,
                    coordinate: &pcs::Proof,
                    first_freeze: &crate::adamw_native_sparse_update::Proof,
                    second_freeze: &crate::adamw_native_sparse_update::Proof| {
        chain::verify_two_update_link(
            scope,
            &LigeroPcs::shipped(),
            TrainingRef {
                binding: &binding0,
                commitments: &training0.commitments,
                public: &public0,
                tokens: &tokens0,
                proof: &training0.proof,
            },
            TrainingRef {
                binding: &binding1,
                commitments: &training1.commitments,
                public: &public1,
                tokens: &tokens1,
                proof: &training1.proof,
            },
            &expected_initial_raw,
            OptimizerRef {
                targets: &p.targets,
                packet: &p.packet,
                chunk: compiled.chunk,
                local_len: compiled.local_len,
                proxy_kind: compiled.proxy_kind,
            },
            &final_tensor.public_root(),
            coordinate,
            first_freeze,
            second_freeze,
        )
    };
    let verified=composed(&scope,&coordinate_proof,&first_freeze,&second_freeze).expect("public composed verifier: whole training -> private AdamW -> actual next training, with all other weights frozen");
    assert_eq!(verified.final_weights.len(), 8);
    assert!(same_root(&verified.final_raw_master, &p.targets[8]));
    let mut wrong_manifest = binding1.clone();
    wrong_manifest.initial_raw_masters[0] = p.targets[7].clone();
    assert!(verify_run(&f1, &training1, &wrong_manifest).is_err());
    assert!(
        require_execution_carriers(
            &binding0,
            &wrong_manifest,
            std::slice::from_ref(&expected_initial_raw)
        )
        .is_err()
    );
    let changed_scope = ApprovedSelection {
        coordinate: index + 1,
        ..scope
    };
    assert!(
        composed(
            &changed_scope,
            &coordinate_proof,
            &first_freeze,
            &second_freeze
        )
        .is_err()
    );
    let mut changed_freeze = first_freeze.clone();
    changed_freeze.selected.responses[0].queries[0].mask_nonce[0] ^= 1;
    assert!(composed(&scope, &coordinate_proof, &changed_freeze, &second_freeze).is_err());
    let mut changed_coordinates = coordinate_proof.clone();
    changed_coordinates.responses[0].queries[0].mask_nonce[0] ^= 1;
    assert!(composed(&scope, &changed_coordinates, &first_freeze, &second_freeze).is_err());
    let mut bad = binding1.clone();
    bad.weights[role] = binding0.weights[role].clone();
    assert!(
        verify_run(&f1, &training1, &bad).is_err(),
        "stale initial weights accepted"
    );
    let mut bad = binding0.clone();
    bad.gradients[role].commitment.root[0] ^= 1;
    assert!(verify_run(&f0, &training0, &bad).is_err());
    let report = serde_json::json!({"sequence":4,"whole_original_training_proofs":2,"training_matrix_parameters":104,"adamw_updated_parameters":1,"adamw_updates":2,"private_boundary_groups":15,"other_103_execution_weights_frozen":true,"raw_fp32_master_preserved":true,"first_updated_execution_weights_consumed_by_second_training":true,"complete_composed_verifier_accepted":true,"altered_claim_controls":5,"r1cs_prover_or_verifier_invoked":false,"full_training_transcript_private":false,"complete_zk_security_guarantee_established":false,"stock_gpu_equivalence":false,"seconds":start.elapsed().as_secs_f64(),"gradient1_is_zero":zero_gradient});
    println!("SSA_TRAINING_HANDOFF {report}");
    if let Some(path) = std::env::var_os("SSA_ADAMW_TRAINING_OUT") {
        let path = std::path::PathBuf::from(path);
        crate::adamw::adamw_ssa_component_tests::save_fixture(&path, "matrix-fp8", p, &report);
        for (i, r) in [(0, &training0), (1, &training1)] {
            std::fs::write(
                path.join(format!("original-training{i}.proof")),
                crate::train_wire::train_proof_to_bytes(&r.proof.training),
            )
            .unwrap();
            std::fs::write(
                path.join(format!("training{i}-endpoints.proof")),
                zkml_reduction::adamw_pcs_wire::joint_to_bytes(&r.proof.endpoints),
            )
            .unwrap();
        }
        std::fs::write(
            path.join("coordinate-joins.proof"),
            zkml_reduction::adamw_pcs_wire::joint_to_bytes(&coordinate_proof),
        )
        .unwrap();
    }
}
