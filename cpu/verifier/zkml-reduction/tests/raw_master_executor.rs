//! Executor/circuit controls only. Byte membership is checked locally here;
//! these tests do not generate a LogUp-GKR proof or establish transcript privacy.
use ark_ff::PrimeField;
use zkml_reduction::adamw_ssa::learning_rate_policy::LearningRatePolicy;
use zkml_reduction::adamw_ssa::private_recipe::{
    LogicalTensorChunk, Recipe, compile_private_recipe_chunk_with_mode,
    execute_private_recipe_chunk, recipe_commitment,
};
use zkml_reduction::adamw_ssa::{AdamwInput, RangeMode};

#[test]
fn raw_fp32_recipe_with_byte_ranges_matches_unchanged_executor() {
    let recipe = Recipe {
        beta1: 0x3f66_6666,
        beta2: 0x3f73_3333,
        epsilon: 0x322b_cc77,
        weight_decay: 0x3c23_d70a,
        learning_rates: [0x3a83_126f, 0x3a03_126f],
    };
    let input = AdamwInput {
        weights: vec![0x2b00_0000],
        gradients: [vec![0], vec![0]],
    };
    let chunk = LogicalTensorChunk::full(1);
    let (nonce, run, profile) = ([7; 32], [2; 32], [3; 32]);
    let digest = recipe_commitment(&recipe, nonce, run, profile);
    let mut compiled = compile_private_recipe_chunk_with_mode(
        &input,
        &recipe,
        nonce,
        run,
        profile,
        digest,
        chunk,
        RangeMode::ByteLookupGkr,
        &LearningRatePolicy::new([[0x3980_0000, 0x3b80_0000]; 2]).unwrap(),
    )
    .unwrap();
    compiled.circuit.check().unwrap();
    let outputs: Vec<_> = compiled
        .circuit
        .outputs
        .iter()
        .map(|w| compiled.circuit.witness[w.raw].into_bigint().0[0] as u32)
        .collect();
    let expected = native_recipe_oracle(&input, &recipe, chunk);
    assert_eq!(outputs, expected);
    assert_eq!(
        execute_private_recipe_chunk(&input, &recipe, chunk).unwrap(),
        expected
    );
    assert!(!compiled.circuit.program.byte_queries.is_empty());
    println!(
        "RAW_FP32_BYTE_RANGE_EXECUTOR gates={} wires={} byte_queries={} outputs={outputs:08x?}",
        compiled.circuit.program.linear.len() + compiled.circuit.program.mul.len(),
        compiled.circuit.witness.len(),
        compiled.circuit.program.byte_queries.len(),
    );
    let result = compiled.circuit.outputs[0].raw;
    compiled.circuit.witness[result] += zkml_reduction::goldilocks::Goldilocks::from(1u64);
    assert!(compiled.circuit.check().is_err());
}

// Independent native-f32 fixture oracle, not the integer executor used by witness preparation.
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
