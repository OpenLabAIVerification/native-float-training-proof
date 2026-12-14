//! Honest-client recipe lifecycle tests, not cryptographic privacy proofs.
//! All fixed nonces/settings in this file are declassified test fixtures.
//! Production callers use CommittedRecipe::fresh and never receive a nonce.
use crate::adamw_committed_recipe::{
    CommittedRecipe, Error, development_learning_rate_policy_for_test,
};
use crate::goldilocks::Goldilocks as B;
use ark_ff::{Field, PrimeField};
use sha2::{Digest, Sha256};
use std::{cell::Cell, collections::HashSet};
use zkml_reduction::adamw_ssa::{
    AdamwInput,
    learning_rate_policy::LearningRatePolicy,
    native_optimizer::{NativeOptimizerCircuit, UpdatedProxyKind},
    private_recipe::{COMMITMENT_DOMAIN, LogicalTensorChunk, Recipe},
};

const DECLASSIFIED_TEST_NONCE: [u8; 32] = [0xa7; 32];
const TEST_RUN: [u8; 32] = [0x22; 32];
const TEST_PROFILE: [u8; 32] = [0x33; 32];

fn recipe() -> Recipe {
    Recipe {
        beta1: 0x3f000000, // .5
        beta2: 0x3f400000, // .75
        epsilon: 0x3a800000,
        weight_decay: 0x3c23d70a,
        learning_rates: [0x3a800000, 0x3a000000],
    }
}

/// Independent construction of the documented public commitment preimage.
/// This uses no private compiler or production recipe_commitment helper.
fn expected_fixture_digest(recipe: &Recipe, run: [u8; 32], profile: [u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(COMMITMENT_DOMAIN);
    h.update(profile);
    h.update(run);
    for word in [
        recipe.beta1,
        recipe.beta2,
        recipe.epsilon,
        recipe.weight_decay,
        recipe.learning_rates[0],
        recipe.learning_rates[1],
    ] {
        h.update(word.to_le_bytes());
    }
    h.update(DECLASSIFIED_TEST_NONCE);
    h.finalize().into()
}

#[test]
fn independently_created_os_handles_have_distinct_public_commitments() {
    let mut digests = HashSet::new();
    for _ in 0..4 {
        let handle = CommittedRecipe::fresh(
            recipe(),
            TEST_RUN,
            TEST_PROFILE,
            development_learning_rate_policy_for_test(),
        )
        .unwrap();
        assert_eq!(handle.run(), TEST_RUN);
        assert_eq!(handle.profile(), TEST_PROFILE);
        assert!(
            digests.insert(handle.digest()),
            "fresh recipe nonce was reused"
        );
    }
    // Uniqueness is a practical RNG regression check, not proof of entropy.
    assert_eq!(digests.len(), 4);
}

#[test]
fn entropy_error_never_returns_a_usable_handle_or_falls_back() {
    for partial_bytes in [0usize, 7, 32] {
        let calls = Cell::new(0);
        let result = CommittedRecipe::fresh_with_entropy_for_test(
            recipe(),
            TEST_RUN,
            TEST_PROFILE,
            development_learning_rate_policy_for_test(),
            |bytes| {
                calls.set(calls.get() + 1);
                assert_eq!(bytes.len(), 32);
                bytes[..partial_bytes].fill(0x5b);
                Err(())
            },
        );
        assert_eq!(calls.get(), 1);
        assert!(
            matches!(result, Err(Error::Entropy)),
            "an entropy failure returned a usable secret handle"
        );
    }
    // This API takes no model/input and creates no PreparedOptimizer until a
    // successful handle exists; there is no error-path compile/prove fallback.
}

#[test]
fn declassified_deterministic_fixture_binds_recipe_run_and_profile() {
    let original = recipe();
    let mut changed = original.clone();
    changed.learning_rates[1] ^= 1;
    let cases = [
        (original.clone(), TEST_RUN, TEST_PROFILE),
        (original.clone(), [0x23; 32], TEST_PROFILE),
        (original.clone(), TEST_RUN, [0x34; 32]),
        (changed, TEST_RUN, TEST_PROFILE),
    ];
    let mut digests = HashSet::new();
    for (r, run, profile) in cases {
        let handle = CommittedRecipe::deterministic_for_test(
            r.clone(),
            DECLASSIFIED_TEST_NONCE,
            run,
            profile,
            development_learning_rate_policy_for_test(),
        )
        .unwrap();
        assert_eq!(handle.digest(), expected_fixture_digest(&r, run, profile));
        assert_eq!(handle.run(), run);
        assert_eq!(handle.profile(), profile);
        assert!(digests.insert(handle.digest()));
    }
    let repeated = CommittedRecipe::deterministic_for_test(
        original.clone(),
        DECLASSIFIED_TEST_NONCE,
        TEST_RUN,
        TEST_PROFILE,
        development_learning_rate_policy_for_test(),
    )
    .unwrap();
    assert_eq!(
        repeated.digest(),
        expected_fixture_digest(&original, TEST_RUN, TEST_PROFILE)
    );
    // Deliberately repeating a declassified fixture is deterministic. This
    // constructor must remain cfg(test), never the production creation path.
}

fn assert_private_fixture_opening(c: &NativeOptimizerCircuit, expected_digest: [u8; 32]) {
    let values = &c.compiled.circuit.witness;
    let read = |wire: usize| values[wire].into_bigint().0[0] as u32;
    let actual_words = c
        .compiled
        .recipe_wires
        .each_ref()
        .map(|word| read(word.raw));
    assert_eq!(actual_words, recipe().words());
    let actual_nonce: [u8; 32] = std::array::from_fn(|byte| {
        c.compiled.nonce_wires[byte]
            .iter()
            .enumerate()
            .map(|(bit, wire)| (read(*wire) as u8) << bit)
            .sum()
    });
    assert_eq!(actual_nonce, DECLASSIFIED_TEST_NONCE);
    assert_eq!(c.compiled.recipe_commitment, expected_digest);
    // Both steps use the same committed beta values and carry their powers.
    assert_eq!(read(c.compiled.coefficients[0].beta1_power.raw), 0x3f000000);
    assert_eq!(read(c.compiled.coefficients[1].beta1_power.raw), 0x3e800000);
    assert_eq!(read(c.compiled.coefficients[0].beta2_power.raw), 0x3f400000);
    assert_eq!(read(c.compiled.coefficients[1].beta2_power.raw), 0x3f100000);
    c.compiled.circuit.check().unwrap();
}

#[test]
fn one_secret_opening_serves_parameters_chunks_and_both_updates() {
    let calls = Cell::new(0);
    let handle = CommittedRecipe::fresh_with_entropy_for_test(
        recipe(),
        TEST_RUN,
        TEST_PROFILE,
        development_learning_rate_policy_for_test(),
        |bytes| {
            calls.set(calls.get() + 1);
            bytes.copy_from_slice(&DECLASSIFIED_TEST_NONCE);
            Ok(())
        },
    )
    .unwrap();
    let digest = handle.digest();
    let input = AdamwInput {
        weights: vec![0x3fa00000], // 1.25, admitted for either proxy format
        gradients: [vec![0x3e000000], vec![0x3e800000]], // .125 and .25
    };
    // Source gradients are numerical field values, not F20 integer limbs.
    let source_gradients = [
        vec![B::from(8u64).inverse().unwrap().into_bigint().0[0]],
        vec![B::from(4u64).inverse().unwrap().into_bigint().0[0]],
    ];
    let mut contexts = HashSet::new();
    for (parameter, chunk, kind) in [
        (
            "wq",
            LogicalTensorChunk {
                logical_tensor_len: 17,
                global_offset: 0,
            },
            UpdatedProxyKind::RepoFp8,
        ),
        (
            "wq",
            LogicalTensorChunk {
                logical_tensor_len: 17,
                global_offset: 16,
            },
            UpdatedProxyKind::RepoFp8,
        ),
        (
            "norm.final",
            LogicalTensorChunk::full(1),
            UpdatedProxyKind::GainF20Rne,
        ),
    ] {
        let prepared = handle
            .prepare(parameter, &input, &source_gradients, chunk, kind)
            .unwrap();
        assert_private_fixture_opening(prepared.compiled_for_test(), digest);
        let context = prepared.policy().context().unwrap();
        assert!(contexts.insert(context.clone()));
        for public_identity in [digest, TEST_RUN, TEST_PROFILE] {
            assert!(context.windows(32).any(|w| w == public_identity.as_slice()));
        }
        assert!(
            !context
                .windows(32)
                .any(|w| w == DECLASSIFIED_TEST_NONCE.as_slice()),
            "public policy context exported the private opening nonce"
        );
        assert_eq!(handle.digest(), digest);
        assert_eq!(calls.get(), 1, "a chunk sampled a different recipe nonce");
        // Drop each large private compiled witness before preparing the next.
    }
    assert_eq!(contexts.len(), 3);
    assert_eq!(calls.get(), 1);
}

/// Bounds are approved public recipe eligibility, while actual rates stay
/// private. The recipe hash format is unchanged; the complete proof context
/// and canonical arithmetic identity additionally bind the selected bounds.
#[test]
fn distinct_explicit_lr_policies_bind_context_and_arithmetic() {
    let broad = development_learning_rate_policy_for_test();
    let narrower = LearningRatePolicy::new([[0x3980_0001, 0x3b7f_ffff]; 2]).unwrap();
    let mut hashes = Vec::new();
    let mut contexts = Vec::new();
    let mut programs = Vec::new();
    for policy in [broad, narrower] {
        let handle = CommittedRecipe::deterministic_for_test(
            recipe(),
            DECLASSIFIED_TEST_NONCE,
            TEST_RUN,
            TEST_PROFILE,
            policy,
        )
        .unwrap();
        assert_eq!(handle.learning_rate_policy(), policy);
        hashes.push(handle.digest());
        let prepared = handle
            .prepare(
                "wq",
                &AdamwInput {
                    weights: vec![0x3fa0_0000],
                    gradients: [vec![0], vec![0]],
                },
                &[vec![0], vec![0]],
                LogicalTensorChunk::full(1),
                UpdatedProxyKind::RepoFp8,
            )
            .unwrap();
        assert_eq!(prepared.policy().lr_policy, policy);
        let context = prepared.policy().context().unwrap();
        let public_bytes = policy.canonical_bytes();
        assert!(
            context
                .windows(public_bytes.len())
                .any(|part| part == public_bytes.as_slice())
        );
        contexts.push(context);
        programs.push(
            prepared
                .compiled_for_test()
                .compiled
                .circuit
                .program
                .digest(),
        );
    }
    assert_eq!(
        hashes[0], hashes[1],
        "the recipe commitment format itself was unintentionally changed"
    );
    assert_ne!(contexts[0], contexts[1]);
    assert_ne!(programs[0], programs[1]);
}
