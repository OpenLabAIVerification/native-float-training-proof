//! Verifier-owned learning-rate approval tests. These are host/circuit checks,
//! not cryptographic proofs or evidence that bounded rates cause learning.
//! Every band and fixed nonce below is an explicit declassified TEST policy;
//! none is a production default or approval for a real training run.
use crate::adamw_native_training::{Binding, MATRIX_ROLES, WeightBoundary};
use crate::adamw_ssa_full_training::ApprovedRun;
use crate::adamw_ssa_training_chain::{ApprovedSelection, approved_optimizer_policy};
use crate::resident::model::forward::ModelDims;
use ark_ff::{Field, PrimeField};
use zkml_reduction::adamw_native_private_pcs::{self as pcs, Root};
use zkml_reduction::adamw_ssa::{
    AdamwInput,
    learning_rate_policy::LearningRatePolicy,
    native_optimizer::{
        NativeOptimizerCircuit, UpdatedProxyKind, compile_native_optimizer, shared_context,
    },
    private_recipe::{LogicalTensorChunk, Recipe, recipe_commitment},
};
use zkml_reduction::adamw_ssa_gkr as kernels;

const RUN: [u8; 32] = [2; 32];
const PROFILE: [u8; 32] = [3; 32];
const DECLASSIFIED_NONCE: [u8; 32] = [0x71; 32];
fn test_band() -> LearningRatePolicy {
    LearningRatePolicy::new([[0x39800000, 0x3b800000]; 2]).unwrap() // TEST: 2^-12..2^-8
}
fn other_test_band() -> LearningRatePolicy {
    LearningRatePolicy::new([[0x39800001, 0x3b000000]; 2]).unwrap()
}
fn recipe() -> Recipe {
    Recipe {
        beta1: 0x3f000000,
        beta2: 0x3f000000,
        epsilon: 0x3a800000,
        weight_decay: 0,
        learning_rates: [0x3a800000, 0x3a000000],
    }
}
fn compile(r: &Recipe, p: &LearningRatePolicy) -> NativeOptimizerCircuit {
    compile_native_optimizer(
        &AdamwInput {
            weights: vec![0x3f800000],
            gradients: [vec![0], vec![0]],
        },
        &[vec![0], vec![0]],
        r,
        DECLASSIFIED_NONCE,
        RUN,
        PROFILE,
        recipe_commitment(r, DECLASSIFIED_NONCE, RUN, PROFILE),
        LogicalTensorChunk::full(1),
        UpdatedProxyKind::RepoFp8,
        p,
    )
    .unwrap()
}
fn root(variables: usize, id: u8) -> Root {
    Root {
        variables,
        commitment: crate::hash_pcs::LigeroCommitment::with_hiding([id; 32], true),
    }
}
fn dims() -> ModelDims {
    ModelDims {
        n_layers: 1,
        n_s_vars: 2,
        n_model_vars: 2,
        n_ff_vars: 1,
        n_dim_vars: 2,
        n_q_heads: 1,
        n_kv_heads: 1,
        n_vocab_vars: 2,
    }
}
fn binding() -> Binding {
    Binding {
        dims: dims(),
        step: 0,
        context: b"host-scope-only".to_vec(),
        weight_boundary: WeightBoundary::ExecutionProxyCarrier,
        initial_raw_masters: vec![root(15, 1)],
        weights: (2..10).map(|id| root(15, id)).collect(),
        gradients: (10..18).map(|id| root(15, id)).collect(),
    }
}

#[test]
fn selected_and_full_run_contexts_bind_the_verifiers_single_global_policy() {
    let digest = [9; 32];
    let a = test_band();
    let b = other_test_band();
    let binding = binding();
    let selection = |lr_policy| ApprovedSelection {
        parameter_index: 0,
        coordinate: 1,
        profile: PROFILE,
        run: RUN,
        recipe_commitment: digest,
        lr_policy,
    };
    assert_ne!(
        selection(a).context(&binding).unwrap(),
        selection(b).context(&binding).unwrap()
    );
    let scope = |lr_policy| ApprovedRun {
        profile: PROFILE,
        run: RUN,
        recipe_commitment: digest,
        lr_policy,
        chunk_variables: 0,
    };
    let approved = scope(a);
    let substituted = scope(b);
    assert_eq!(
        approved.plan(dims()).unwrap(),
        substituted.plan(dims()).unwrap()
    );
    assert_ne!(
        approved.context(dims()).unwrap(),
        substituted.context(dims()).unwrap()
    );
    // Every parameter chunk inherits the SAME verifier-owned bounds. The proof
    // packet has no authority to nominate its own alternative rate band.
    for chunk in approved.plan(dims()).unwrap() {
        let logical = LogicalTensorChunk {
            logical_tensor_len: chunk.logical_tensor_len,
            global_offset: chunk.offset,
        };
        let expected = shared_context(
            MATRIX_ROLES[chunk.parameter],
            logical,
            chunk.len,
            UpdatedProxyKind::RepoFp8,
            RUN,
            PROFILE,
            digest,
            &a,
        )
        .unwrap();
        assert_eq!(approved.chunk_context(chunk).unwrap(), expected);
        assert_ne!(expected, substituted.chunk_context(chunk).unwrap());
    }
}

#[test]
fn changing_only_public_bounds_cannot_relabel_a_canonical_statement() {
    let r = recipe();
    let digest = recipe_commitment(&r, DECLASSIFIED_NONCE, RUN, PROFILE);
    let chunk = LogicalTensorChunk::full(1);
    let policy = |lr_policy| {
        approved_optimizer_policy(
            "wq",
            1,
            chunk,
            UpdatedProxyKind::RepoFp8,
            RUN,
            PROFILE,
            digest,
            lr_policy,
        )
        .unwrap()
    };
    let a = policy(test_band());
    let b = policy(other_test_band());
    let expected = a.rebuild().unwrap();
    let p = &expected.program;
    let statement = kernels::Statement {
        shape_sha256: p.digest(),
        context: expected.context,
        witness: root(p.wires.next_power_of_two().trailing_zeros() as usize, 21),
        operands: root(
            (kernels::trace_variables(p).unwrap() + 3).max(pcs::MIN_VARIABLES),
            22,
        ),
        wires: p.wires,
        operations: p.linear.len() + p.mul.len(),
    };
    kernels::validate(p, &statement).unwrap();
    assert_ne!(a.context().unwrap(), b.context().unwrap());
    assert!(b.preflight_statement(&statement).is_err());
    // Even changing the context to the alternative policy cannot repair the
    // committed arithmetic identity. Bounds are enforced in the gate program.
    let mut relabelled = statement;
    relabelled.context = b.context().unwrap();
    assert!(b.preflight_statement(&relabelled).is_err());
}

#[test]
fn both_bounds_check_the_same_sha_committed_private_rate_words() {
    let r = recipe();
    let rates = r.learning_rates;
    let exact = LearningRatePolicy::new(rates.map(|word| [word, word])).unwrap();
    let good = compile(&r, &exact);
    good.compiled.circuit.check().unwrap();
    let values = &good.compiled.circuit.witness;
    for (step, raw) in rates.into_iter().enumerate() {
        let word = &good.compiled.recipe_wires[4 + step];
        assert_eq!(values[word.raw].into_bigint().0[0], raw as u64);
    }
    let digest = good.compiled.recipe_commitment;
    drop(good);
    for (step, lower_violation) in [(0usize, true), (1, false)] {
        let mut bounds = rates.map(|word| [word, word]);
        if lower_violation {
            bounds[step] = [rates[step] + 1, rates[step] + 1];
        } else {
            bounds[step] = [rates[step] - 1, rates[step] - 1];
        }
        let excludes_one = LearningRatePolicy::new(bounds).unwrap();
        let bad = compile(&r, &excludes_one);
        // Same recipe and nonce: SHA opens honestly. Only the public bound
        // relation disagrees, and compilation does not hide a host refusal.
        assert_eq!(bad.compiled.recipe_commitment, digest);
        assert!(
            bad.compiled.circuit.check().is_err(),
            "step {step} accepted an excluded committed rate"
        );
    }
}

#[test]
fn approved_positive_rates_do_not_assert_nonzero_weight_changes() {
    let r = recipe();
    let good = compile(&r, &test_band());
    good.compiled.circuit.check().unwrap();
    // Zero gradients and zero decay legitimately preserve W in both updates.
    // A nonzero LR floor is policy enforcement, not proof of useful learning.
    for output in [0usize, 3] {
        let wire = good.compiled.circuit.outputs[output].raw;
        assert_eq!(
            good.compiled.circuit.witness[wire].into_bigint().0[0],
            0x3f800000
        );
    }
    drop(good);
    let tiny = Recipe {
        learning_rates: [1, 1],
        ..r
    };
    let excluded = compile(&tiny, &test_band());
    assert!(
        excluded.compiled.circuit.check().is_err(),
        "minimum subnormal LR escaped the explicit test band"
    );
}

/// Genuine proof regression for the difference between arithmetic correctness
/// and external approval. The tiny rate is deliberately declassified test data,
/// and its broad mathematical control policy is NOT approval for a real run.
#[test]
#[ignore = "real private AdamW proof; sole proof job max4threads; optional ADAMW_TINY_POLICY_OUT"]
fn tiny_rate_proof_rejected_under_approved_policy() {
    use crate::adamw_committed_recipe::{CommittedRecipe, Error as RecipeError};
    use crate::goldilocks::Goldilocks as B;
    use zkml_reduction::adamw_ssa_handoff as shared;

    let tiny_recipe = Recipe {
        beta1: 0x3f000000,
        beta2: 0x3f400000,
        epsilon: 0x3a800000,
        weight_decay: 0x3c23d70a,
        learning_rates: [1, 1], // declassified minimum positive subnormal
    };
    let input = AdamwInput {
        weights: vec![0x3fa00000],
        gradients: [vec![0x3e000000], vec![0x3e800000]],
    };
    let sources = [
        vec![B::from(8u64).inverse().unwrap().into_bigint().0[0]],
        vec![B::from(4u64).inverse().unwrap().into_bigint().0[0]],
    ];
    let chunk = LogicalTensorChunk::full(1);
    // The strict public band fails closed in the normal fresh constructor,
    // before any private commitment or proof job. The separate direct-compiler
    // host test above still checks the same bound inside the arithmetic gates.
    let strict = test_band();
    assert!(matches!(
        CommittedRecipe::fresh(tiny_recipe.clone(), RUN, PROFILE, strict),
        Err(RecipeError::Policy)
    ));

    // Deliberately request a permissive CONTROL, with no implicit fallback.
    let permissive = LearningRatePolicy::mathematical_domain_controls();
    let handle = CommittedRecipe::fresh(tiny_recipe, RUN, PROFILE, permissive).unwrap();
    let prepared = handle
        .prepare(
            "matrix-fp8",
            &input,
            &sources,
            chunk,
            UpdatedProxyKind::RepoFp8,
        )
        .unwrap();
    {
        let c = prepared.compiled_for_test();
        let values = &c.compiled.circuit.witness;
        for role in [7usize, 8] {
            assert_eq!(
                values[c.groups[role].wires[0]].into_bigint().0[0],
                0x3fa00000,
                "tiny-rate update unexpectedly changed raw W"
            );
        }
        for role in 0..4 {
            let raw = values[c.groups[role].wires[0]].into_bigint().0[0] as u32;
            assert_ne!(raw & 0x7fff_ffff, 0, "moment role {role} did not update");
        }
        c.compiled.circuit.check().unwrap();
    }
    let boundaries = prepared.commit_boundaries().unwrap();
    let started = std::time::Instant::now();
    let live = crate::adamw_ssa_handoff::prove(prepared, boundaries).unwrap();
    let proving_seconds = started.elapsed().as_secs_f64();
    let p = &live.proof;
    assert_eq!(p.policy.lr_policy, permissive);
    let verified = std::time::Instant::now();
    shared::verify_adamw(&p.policy, &p.targets, &p.packet).unwrap();
    let verification_seconds = verified.elapsed().as_secs_f64();
    // Retain the SAME recipe commitment and proof. An independently approved
    // stricter band cannot be substituted by relabelling packet metadata.
    let mut approved_policy = p.policy.clone();
    approved_policy.lr_policy = strict;
    assert_eq!(
        approved_policy.recipe_commitment,
        p.policy.recipe_commitment
    );
    assert_ne!(
        approved_policy.context().unwrap(),
        p.policy.context().unwrap()
    );
    assert!(shared::verify_adamw(&approved_policy, &p.targets, &p.packet).is_err());
    let report = serde_json::json!({
        "schema":"tiny-lr-approval-regression-v1",
        "declassified_test_rate_words":["00000001","00000001"],
        "explicit_permissive_mathematical_control":true,
        "approved_as_real_training_run":false,
        "genuine_private_adamw_control_proof_accepted":true,
        "strict_band_rejected_before_proving":true,
        "same_proof_rejected_under_strict_verifier_policy":true,
        "raw_w1_w2_unchanged":true,"all_four_moment_outputs_nonzero":true,
        "proving_seconds":proving_seconds,"verification_seconds":verification_seconds,
        "training_provenance_verified":false,"stock_gpu_equivalence_verified":false,
        "privacy_status":"conditional native composition; this is declassified test data, not real-run approval"
    });
    if let Some(path) = std::env::var_os("ADAMW_TINY_POLICY_OUT") {
        super::adamw_ssa_component_tests::save_fixture(
            std::path::Path::new(&path),
            "matrix-fp8",
            p,
            &report,
        );
    }
    println!("tiny_lr_approval_regression {report}");
}
