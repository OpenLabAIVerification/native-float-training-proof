//! Public synthetic optimizer fixtures. These tests establish chunk arithmetic,
//! not training-gradient provenance, cross-proof privacy or GPU equivalence.
use ark_ff::PrimeField;
use zkml_reduction::adamw_ssa::AdamwInput;
use zkml_reduction::adamw_ssa::learning_rate_policy::LearningRatePolicy;
use zkml_reduction::adamw_ssa::private_recipe::{
    LogicalTensorChunk, PrivateRecipeCircuit, Recipe, compile_private_recipe_chunk_with_mode,
    execute_private_recipe, execute_private_recipe_chunk, recipe_commitment,
};
use zkml_reduction::adamw_ssa::{CircuitError, RangeMode};

const RUN: [u8; 32] = [0x72; 32];
const PROFILE: [u8; 32] = [0x32; 32];
const NONCE: [u8; 32] = [0x62; 32];

// Declassified host fixtures choose explicit bounds, never a production default.
fn compile_chunk(
    input: &AdamwInput,
    recipe: &Recipe,
    nonce: [u8; 32],
    run: [u8; 32],
    profile: [u8; 32],
    digest: [u8; 32],
    chunk: LogicalTensorChunk,
) -> Result<PrivateRecipeCircuit, CircuitError> {
    let policy = LearningRatePolicy::new([[0x3980_0000, 0x3b80_0000]; 2]).unwrap();
    compile_private_recipe_chunk_with_mode(
        input,
        recipe,
        nonce,
        run,
        profile,
        digest,
        chunk,
        RangeMode::ByteLookupGkr,
        &policy,
    )
}

fn recipe() -> Recipe {
    Recipe {
        beta1: 0x3f66_6666,
        beta2: 0x3f73_3333,
        epsilon: 0x322b_cc77,
        weight_decay: 0x3c23_d70a,
        learning_rates: [0x3a83_126f, 0x3a03_126f],
    }
}

fn input(n: usize) -> AdamwInput {
    AdamwInput {
        weights: (0..n).map(|i| 0x3f00_0000 + i as u32 * 131).collect(),
        gradients: [
            (0..n).map(|i| 0x3a80_0001 + i as u32 * 1_237).collect(),
            (0..n).map(|i| 0x3b00_0001 + i as u32 * 757).collect(),
        ],
    }
}

fn slice(input: &AdamwInput, start: usize, n: usize) -> AdamwInput {
    AdamwInput {
        weights: input.weights[start..start + n].to_vec(),
        gradients: input
            .gradients
            .each_ref()
            .map(|g| g[start..start + n].to_vec()),
    }
}

fn output_words(c: &PrivateRecipeCircuit) -> Vec<u32> {
    c.circuit
        .outputs
        .iter()
        .map(|w| c.circuit.witness[w.raw].into_bigint().0[0] as u32)
        .collect()
}

fn selected(full: &[u32], logical_n: usize, start: usize, n: usize) -> Vec<u32> {
    (0..6)
        .flat_map(|block| full[block * logical_n + start..block * logical_n + start + n].to_vec())
        .collect()
}

#[test]
fn prefix_uses_logical_tensor_and_global_offset() {
    for (logical_n, offset, expected) in [
        (8, 0, vec![false; 8]),
        (16, 8, vec![true; 8]),
        (
            24,
            12,
            vec![true, true, true, true, false, false, false, false],
        ),
        (24, 16, vec![false; 8]),
    ] {
        let chunk = LogicalTensorChunk {
            logical_tensor_len: logical_n,
            global_offset: offset,
        };
        for (i, value) in expected.into_iter().enumerate() {
            assert_eq!(chunk.uses_separate_second_moment(i).unwrap(), value);
        }
    }
}

#[test]
fn chunk_execution_reassembles_full_logical_tensor() {
    for logical_n in [8, 16, 24, 33, 64] {
        let full_input = input(logical_n);
        let full =
            native_recipe_oracle(&full_input, &recipe(), LogicalTensorChunk::full(logical_n));
        assert_eq!(
            execute_private_recipe(&full_input, &recipe()).unwrap(),
            full
        );
        for chunk_size in [1, 7, 8, 16] {
            let mut rebuilt = vec![0; 6 * logical_n];
            for offset in (0..logical_n).step_by(chunk_size) {
                let n = chunk_size.min(logical_n - offset);
                let out = execute_private_recipe_chunk(
                    &slice(&full_input, offset, n),
                    &recipe(),
                    LogicalTensorChunk {
                        logical_tensor_len: logical_n,
                        global_offset: offset,
                    },
                )
                .unwrap();
                for block in 0..6 {
                    rebuilt[block * logical_n + offset..block * logical_n + offset + n]
                        .copy_from_slice(&out[block * n..(block + 1) * n]);
                }
            }
            assert_eq!(
                rebuilt, full,
                "logical_n={logical_n}, chunk_size={chunk_size}"
            );
        }
    }
}

/// Find a deterministic ordinary finite example in which the second update's
/// fused sum differs from a rounded product followed by a rounded sum. Native
/// f32 is used only to choose a public regression fixture, not as a proof rule.
fn rounding_counterexample() -> AdamwInput {
    let omb2 = 1.0f32 - f32::from_bits(recipe().beta2);
    let beta2 = f32::from_bits(recipe().beta2);
    for i in 0..4_096u32 {
        let g1 = f32::from_bits(0x3a80_0001 + i * 1_237);
        let g2 = f32::from_bits(0x3b00_0001 + i * 757);
        let v1 = (omb2 * g1) * g1;
        let vd = beta2 * v1;
        let sg = omb2 * g2;
        if sg.mul_add(g2, vd).to_bits() != ((sg * g2) + vd).to_bits() {
            return AdamwInput {
                weights: vec![0x3f00_0000],
                gradients: [vec![g1.to_bits()], vec![g2.to_bits()]],
            };
        }
    }
    panic!("the public finite rounding fixture search found no example");
}

#[test]
fn scalar_and_vector_placements_can_change_the_result() {
    let one = rounding_counterexample();
    let scalar =
        execute_private_recipe_chunk(&one, &recipe(), LogicalTensorChunk::full(8)).unwrap();
    let vector =
        execute_private_recipe_chunk(&one, &recipe(), LogicalTensorChunk::full(16)).unwrap();
    assert_eq!(
        scalar,
        native_recipe_oracle(&one, &recipe(), LogicalTensorChunk::full(8))
    );
    assert_eq!(
        vector,
        native_recipe_oracle(&one, &recipe(), LogicalTensorChunk::full(16))
    );
    assert_ne!(
        scalar[5], vector[5],
        "second moment after update2 must expose the rounding distinction"
    );

    // Three distinct length8 tensors retain scalar paths. Treating them as one
    // length24 tensor incorrectly gives the first two tensors vector paths.
    let tail = execute_private_recipe_chunk(
        &one,
        &recipe(),
        LogicalTensorChunk {
            logical_tensor_len: 24,
            global_offset: 16,
        },
    )
    .unwrap();
    let flattened_first = execute_private_recipe_chunk(
        &one,
        &recipe(),
        LogicalTensorChunk {
            logical_tensor_len: 24,
            global_offset: 0,
        },
    )
    .unwrap();
    assert_eq!(scalar, tail);
    assert_eq!(vector, flattened_first);
}

#[test]
fn compiled_chunk_straddles_vector_prefix_and_matches_full_execution() {
    let r = recipe();
    let full_input = input(24);
    let chunk_input = slice(&full_input, 15, 2);
    let digest = recipe_commitment(&r, NONCE, RUN, PROFILE);
    let c = compile_chunk(
        &chunk_input,
        &r,
        NONCE,
        RUN,
        PROFILE,
        digest,
        LogicalTensorChunk {
            logical_tensor_len: 24,
            global_offset: 15,
        },
    )
    .unwrap();
    c.circuit.check().unwrap();
    let full = native_recipe_oracle(&full_input, &r, LogicalTensorChunk::full(24));
    assert_eq!(execute_private_recipe(&full_input, &r).unwrap(), full);
    assert_eq!(output_words(&c), selected(&full, 24, 15, 2));
}

#[test]
fn compiled_full_chunk_matches_independent_native_two_step_oracle() {
    let r = recipe();
    let v = input(2);
    let chunk = LogicalTensorChunk::full(2);
    let digest = recipe_commitment(&r, NONCE, RUN, PROFILE);
    let compiled = compile_chunk(&v, &r, NONCE, RUN, PROFILE, digest, chunk).unwrap();
    compiled.circuit.check().unwrap();
    assert_eq!(output_words(&compiled), native_recipe_oracle(&v, &r, chunk));
}

#[test]
fn invalid_chunk_metadata_and_shapes_fail_closed() {
    let r = recipe();
    let digest = recipe_commitment(&r, NONCE, RUN, PROFILE);
    for (v, chunk) in [
        (input(1), LogicalTensorChunk::full(0)),
        (input(0), LogicalTensorChunk::full(1)),
        (input(65), LogicalTensorChunk::full(65)),
        (
            input(2),
            LogicalTensorChunk {
                logical_tensor_len: 16,
                global_offset: 15,
            },
        ),
        (
            input(1),
            LogicalTensorChunk {
                logical_tensor_len: usize::MAX,
                global_offset: usize::MAX,
            },
        ),
    ] {
        assert!(execute_private_recipe_chunk(&v, &r, chunk).is_err());
        assert!(compile_chunk(&v, &r, NONCE, RUN, PROFILE, digest, chunk).is_err());
    }
    let mut wrong_gradient = input(1);
    wrong_gradient.gradients[1].clear();
    assert!(
        execute_private_recipe_chunk(&wrong_gradient, &r, LogicalTensorChunk::full(1)).is_err()
    );
    assert!(
        compile_chunk(
            &wrong_gradient,
            &r,
            NONCE,
            RUN,
            PROFILE,
            digest,
            LogicalTensorChunk::full(1)
        )
        .is_err()
    );
}

#[test]
fn chunk_topology_does_not_depend_on_secret_values() {
    let r = recipe();
    let digest = recipe_commitment(&r, NONCE, RUN, PROFILE);
    let chunk = LogicalTensorChunk {
        logical_tensor_len: 16,
        global_offset: 9,
    };
    let a = compile_chunk(&input(1), &r, NONCE, RUN, PROFILE, digest, chunk).unwrap();
    let mut changed_input = input(1);
    changed_input.weights[0] = 0xbf00_0000;
    changed_input.gradients[1][0] ^= 0x8000_0000;
    let mut changed_recipe = r;
    changed_recipe.beta1 = 0x3f00_0000;
    let b = compile_chunk(
        &changed_input,
        &changed_recipe,
        [0x83; 32],
        RUN,
        PROFILE,
        digest,
        chunk,
    )
    .unwrap();
    assert_eq!(a.circuit.program, b.circuit.program);
    a.circuit.check().unwrap();
    assert!(
        b.circuit.check().is_err(),
        "different secrets cannot open the fixed recipe commitment"
    );
}

// Independent native-f32 fixture oracle; no calls to the project reference.
fn native_recipe_oracle(
    input: &AdamwInput,
    recipe: &Recipe,
    chunk: LogicalTensorChunk,
) -> Vec<u32> {
    use std::hint::black_box as runtime;
    let decode = |raw| runtime(f32::from_bits(raw));
    let beta1 = decode(recipe.beta1);
    let beta2 = decode(recipe.beta2);
    let epsilon = decode(recipe.epsilon);
    let decay_rate = decode(recipe.weight_decay);
    let one_minus_beta1 = runtime(1.0f32 - beta1);
    let one_minus_beta2 = runtime(1.0f32 - beta2);
    let mut weights: Vec<f32> = input.weights.iter().copied().map(decode).collect();
    let mut moments = vec![0.0f32; weights.len()];
    let mut squares = vec![0.0f32; weights.len()];
    let mut beta1_power = 1.0f32;
    let mut beta2_power = 1.0f32;
    let mut result = Vec::with_capacity(6 * weights.len());
    let prefix_end = chunk.logical_tensor_len - chunk.logical_tensor_len % 16;
    for step in 0..2 {
        let rate = decode(recipe.learning_rates[step]);
        beta1_power = runtime(beta1_power * beta1);
        beta2_power = runtime(beta2_power * beta2);
        let correction1 = runtime(1.0f32 - beta1_power);
        let correction2 = runtime(1.0f32 - beta2_power);
        let bias_sqrt = runtime(correction2.sqrt());
        let negative_step = runtime(runtime(-rate) / correction1);
        let lr_decay = runtime(rate * decay_rate);
        let decay = runtime(1.0f32 - lr_decay);
        for i in 0..weights.len() {
            let gradient = decode(input.gradients[step][i]);
            let decayed_weight = runtime(weights[i] * decay);
            let difference = runtime(gradient - moments[i]);
            let next_moment = runtime(one_minus_beta1.mul_add(difference, moments[i]));
            let old_square = runtime(squares[i] * beta2);
            let scaled_gradient = runtime(one_minus_beta2 * gradient);
            let next_square = if chunk.global_offset + i < prefix_end {
                let product = runtime(scaled_gradient * gradient);
                runtime(old_square + product)
            } else {
                runtime(scaled_gradient.mul_add(gradient, old_square))
            };
            let square_root = runtime(next_square.sqrt());
            let corrected_root = runtime(square_root / bias_sqrt);
            let denominator = runtime(corrected_root + epsilon);
            let scaled_moment = runtime(negative_step * next_moment);
            let delta = runtime(scaled_moment / denominator);
            weights[i] = runtime(decayed_weight + delta);
            moments[i] = next_moment;
            squares[i] = next_square;
        }
        for values in [&weights, &moments, &squares] {
            result.extend(values.iter().map(|value| value.to_bits()));
        }
    }
    result
}
