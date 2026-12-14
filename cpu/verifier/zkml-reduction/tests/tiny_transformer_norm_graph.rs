//! Native normalization operation graph checks; no training proof is generated.
use ark_ff::One;
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::{fp32_graph::Graph, tiny_transformer_norm_graph as norm},
};

fn build(mode: &str) -> (Graph, norm::Outputs) {
    let mut graph = Graph::new(if mode == "residual" { 72 } else { 40 });
    let input: Vec<_> = (0..32).collect();
    let gains: Vec<_> = (graph.input_len - 8..graph.input_len).collect();
    let outputs = match mode {
        "bf16" => norm::append(&mut graph, &input, &gains),
        "fp32" => norm::append_fp32(&mut graph, &input, &gains),
        "residual" => {
            norm::append_residual(&mut graph, &input, &(32..64).collect::<Vec<_>>(), &gains)
        }
        _ => panic!("test mode"),
    }
    .unwrap();
    graph.outputs = outputs.ordered();
    graph.validate().unwrap();
    (graph, outputs)
}

#[test]
fn bf16_copies_signed_zero_and_ftz_are_separate_proved_steps() {
    let (graph, outputs) = build("bf16");
    let mut input = vec![0x8000_0000; 32];
    input[0] = 0x3f80_8000; // BF16 midpoint, tie rounds down to +1.
    input[1] = 0x0001_0000; // BF16 subnormal survives copy, then FTZ in arithmetic.
    input[2] = 0x8001_0000;
    input.extend([0x3f80_8000; 8]);
    let values = graph.eval(&input).unwrap();
    assert_eq!(values[outputs.input_fp32[0]], 0x3f80_0000);
    assert_eq!(values[outputs.input_fp32[1]], input[1]);
    assert_eq!(values[outputs.input_fp32[2]], input[2]);
    assert!(
        outputs
            .gain_bf16
            .iter()
            .all(|&id| values[id] == 0x3f80_0000)
    );
    assert_eq!(values[outputs.output_bf16[1]], 0);
    assert_eq!(values[outputs.output_bf16[2]], 0x8000_0000);
    assert!(
        outputs.output_bf16[3..]
            .iter()
            .all(|&id| values[id] == 0x8000_0000)
    );
    assert!(
        outputs
            .normalized_bf16
            .iter()
            .chain(&outputs.output_bf16)
            .all(|&id| values[id] & 0xffff == 0)
    );
}

#[test]
fn residual_norm_retains_the_unrounded_fp32_addition() {
    let (graph, outputs) = build("residual");
    let mut input = vec![1f32.to_bits(); 32];
    let mut right = vec![0; 32];
    right[0] = (1f32 / 1024f32).to_bits();
    input.extend(right);
    input.extend([1f32.to_bits(); 8]);
    let values = graph.eval(&input).unwrap();
    let residual = values[outputs.input_fp32[0]];
    assert_eq!(residual, (1f32 + 1f32 / 1024f32).to_bits());
    assert_ne!(residual & 0xffff, 0);
    let (rounded_graph, rounded_outputs) = build("bf16");
    let mut rounded_input: Vec<_> = outputs.input_fp32.iter().map(|&id| values[id]).collect();
    rounded_input.extend([1f32.to_bits(); 8]);
    let rounded_values = rounded_graph.eval(&rounded_input).unwrap();
    assert_ne!(
        values[outputs.inverse_rms[0]],
        rounded_values[rounded_outputs.inverse_rms[0]]
    );
}

#[test]
fn native_normalized_output_has_actual_constraints_and_rejects_tampering() {
    let (graph, outputs) = build("bf16");
    let mut input: Vec<_> = (0..32)
        .map(|i| ((i % 8 + 1) as f32 / 16f32).to_bits())
        .collect();
    input.extend([1.003f32.to_bits(); 8]);
    let subgraph = graph.subgraph(&[outputs.output_bf16[0]]).unwrap();
    let projected = subgraph.project_inputs(&input).unwrap();
    let mut compiled = subgraph.graph.compile(&projected).unwrap();
    compiled.circuit.check().unwrap();
    let output_word = compiled.output_words[0].raw;
    compiled.circuit.witness[output_word] += B::one();
    assert!(compiled.circuit.check().is_err());
}

#[test]
fn normalization_api_fails_closed_on_the_wrong_shape_or_node() {
    let mut graph = Graph::new(40);
    let input: Vec<_> = (0..32).collect();
    let gain: Vec<_> = (32..40).collect();
    assert!(norm::append(&mut graph, &input[..31], &gain).is_err());
    assert!(norm::append(&mut graph, &input, &gain[..7]).is_err());
    assert!(norm::append_residual(&mut graph, &input, &input[..31], &gain).is_err());
    let mut invalid = input.clone();
    invalid[31] = graph.nodes.len();
    assert!(norm::append_fp32(&mut graph, &invalid, &gain).is_err());
}

fn words(value: &serde_json::Value, name: &str) -> Vec<u32> {
    value[name]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap().try_into().unwrap())
        .collect()
}

/// The input/expected words are unit calls to the original native objects,
/// including both actual embedding inputs and synthetic rounding stress cases.
#[test]
#[ignore = "requires TINY_TRANSFORMER_NORM_NATIVE_CASES from capture_native_norm.py"]
fn graph_matches_unchanged_native_normalization_objects_bit_for_bit() {
    let filename = std::env::var_os("TINY_TRANSFORMER_NORM_NATIVE_CASES").unwrap();
    let capture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(filename).unwrap()).unwrap();
    assert_eq!(
        capture["status"],
        "captured_from_unchanged_frozen_native_objects"
    );
    assert_eq!(capture["canonical_reference_modified"], false);
    let cases = capture["cases"].as_array().unwrap();
    assert!(cases.len() >= 6);
    for case in cases {
        let mode = case["mode"].as_str().unwrap();
        let (graph, outputs) = build(mode);
        let mut input = words(case, "input");
        if mode == "residual" {
            input.extend(words(case, "right"));
        }
        input.extend(words(case, "gain"));
        let values = graph.eval(&input).unwrap();
        for (name, ids) in [
            ("gain_bf16", outputs.gain_bf16.as_slice()),
            ("sum_squares", outputs.sum_squares.as_slice()),
            ("inverse_rms", outputs.inverse_rms.as_slice()),
            ("normalized_bf16", outputs.normalized_bf16.as_slice()),
            ("output_bf16", outputs.output_bf16.as_slice()),
        ] {
            let actual: Vec<_> = ids.iter().map(|&id| values[id]).collect();
            assert_eq!(actual, words(case, name), "{} {name}", case["name"]);
        }
        eprintln!(
            "{}: native words match; mode={mode}; nodes={}",
            case["name"],
            graph.nodes.len()
        );
    }
}
