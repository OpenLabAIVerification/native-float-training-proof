//! Native causal probability/VJP checks; no cryptographic proof is generated.
use ark_ff::{One, PrimeField};
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::{
        fp32_graph::{Graph, Node},
        tiny_transformer_attention_graph as attention,
    },
};

fn inputs(scores: [u32; 16], incoming: [u32; 16]) -> Vec<u32> {
    scores.into_iter().chain(incoming).collect()
}
fn ordinary() -> Vec<u32> {
    let scores = std::array::from_fn(|i| ((i as f32 - 7.5) / 4.).to_bits());
    let incoming = std::array::from_fn(|i| ((i as f32 % 5. - 2.) / 4.).to_bits());
    inputs(scores, incoming)
}

#[test]
fn fixed_attention_layout_preserves_causal_zeros_and_rounded_probabilities() {
    let (graph, outputs) = attention::recipe();
    graph.validate().unwrap();
    assert_eq!(graph.input_len, 32);
    assert_eq!(graph.outputs.len(), 76);
    let values = graph.eval(&inputs([0; 16], [1f32.to_bits(); 16])).unwrap();
    for row in 0..4 {
        assert_eq!(values[outputs.row_maximum[row]], 0);
        assert_eq!(
            values[outputs.denominator[row]],
            ((row + 1) as f32).to_bits()
        );
        for column in 0..4 {
            let index = row * 4 + column;
            if column > row {
                assert_eq!(
                    values[outputs.masked_scores[index]],
                    (-998244352f32).to_bits()
                );
                assert_eq!(values[outputs.exponential[index]], 0);
                assert_eq!(values[outputs.probability[index]], 0);
                assert_eq!(values[outputs.score_gradient[index]], 0);
            } else {
                assert_eq!(values[outputs.exponential[index]], 1f32.to_bits());
                assert_eq!(values[outputs.probability[index]] & 0xffff, 0);
            }
        }
    }
    // BF16 probability rounding is present; this is not an ideal real softmax.
    assert_eq!(values[outputs.probability[8]], 0x3eab_0000);
    // The actual assembler obtains the PV adjoint only after probabilities
    // exist. Its backward input nodes therefore appear after the forward DAG.
    let mut staged = Graph::new(16);
    let forward = attention::append_forward(&mut staged, &(0..16).collect::<Vec<_>>()).unwrap();
    let incoming = (0..16)
        .map(|_| staged.constant(1f32.to_bits()))
        .collect::<Vec<_>>();
    assert!(incoming[0] > *forward.probability.last().unwrap());
    let backward = attention::append_backward(&mut staged, &forward, &incoming).unwrap();
    staged.outputs = forward
        .probability
        .iter()
        .chain(&backward)
        .copied()
        .collect();
    let staged_values = staged.eval(&[0; 16]).unwrap();
    assert_eq!(
        forward
            .probability
            .iter()
            .map(|&id| staged_values[id])
            .collect::<Vec<_>>(),
        outputs
            .probability
            .iter()
            .map(|&id| values[id])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        backward
            .iter()
            .map(|&id| staged_values[id])
            .collect::<Vec<_>>(),
        outputs
            .score_gradient
            .iter()
            .map(|&id| values[id])
            .collect::<Vec<_>>()
    );
}

#[test]
fn attention_api_rejects_bad_shapes_and_missing_operands() {
    let mut graph = Graph::new(32);
    let scores = (0..16).collect::<Vec<_>>();
    let incoming = (16..32).collect::<Vec<_>>();
    assert!(attention::append(&mut graph, &scores[..15], &incoming).is_err());
    assert!(attention::append(&mut graph, &scores, &incoming[..15]).is_err());
    let mut missing = scores.clone();
    missing[15] = 32;
    assert!(attention::append(&mut graph, &missing, &incoming).is_err());
    assert!(attention::append_forward(&mut graph, &scores[..15]).is_err());
    let forward = attention::append_forward(&mut graph, &scores).unwrap();
    assert!(attention::append_backward(&mut graph, &forward, &incoming[..15]).is_err());
    let mut malformed = forward.clone();
    malformed.denominator[0] = usize::MAX;
    assert!(attention::append_backward(&mut graph, &malformed, &incoming).is_err());
}

#[test]
fn native_fmax_ftz_and_per_add_bf16_gradient_reduction_regressions() {
    let (graph, outputs) = attention::recipe();
    for (stored, maximum) in [(0x0001_0000, 0), (0x8001_0000, 0x8000_0000)] {
        let values = graph
            .eval(&inputs([stored; 16], [1f32.to_bits(); 16]))
            .unwrap();
        for row in 0..4 {
            assert_eq!(values[outputs.masked_scores[row * 4]], stored);
            assert_eq!(values[outputs.row_maximum[row]], maximum);
        }
    }
    let row = [
        0xc000_0000,
        0xbf00_0000,
        0x8000_0000,
        0,
        0x3e00_0000,
        0x3eab_0000,
        0x3f80_0000,
        0x4000_0000,
    ];
    let incoming = std::array::from_fn(|index| row[index % 8]);
    let values = graph.eval(&inputs([0; 16], incoming)).unwrap();
    // Captured native case1: reducing the four BF16 products rounds after
    // EVERY add. Its positive sum is0x3e5e0000, versus0x3e5d0000 if rounded once.
    assert_eq!(
        outputs.score_gradient[12..16]
            .iter()
            .map(|&id| values[id])
            .collect::<Vec<_>>(),
        [0xbe3e_0000, 0xbe08_0000, 0x3d08_0000, 0x3e91_0000]
    );
}

#[test]
fn attention_domains_survive_pruning_and_masked_gradients_are_constant_zero() {
    let (graph, outputs) = attention::recipe();
    for output in [outputs.probability[12], outputs.score_gradient[12]] {
        let subgraph = graph.subgraph(&[output]).unwrap();
        assert!(
            subgraph
                .graph
                .nodes
                .iter()
                .any(|node| matches!(node, Node::NativeUnary { op: zkml_reduction::private_training::fp32_graph::NativeUnary::FloorSmall, .. }))
        );
        let valid = ordinary();
        subgraph
            .graph
            .eval(&subgraph.project_inputs(&valid).unwrap())
            .unwrap();
        let mut invalid = valid.clone();
        invalid[12] = f32::MAX.to_bits();
        assert!(
            subgraph
                .graph
                .eval(&subgraph.project_inputs(&invalid).unwrap())
                .is_err()
        );
    }
    let masked = graph.subgraph(&[outputs.score_gradient[1]]).unwrap();
    assert!(masked.input_indices.is_empty());
    assert_eq!(masked.graph.eval(&[]).unwrap()[masked.graph.outputs[0]], 0);
}

#[test]
fn attention_actual_gates_bind_native_vjp_intermediates_and_program_shape() {
    let (graph, outputs) = attention::recipe();
    let selected = [outputs.probability[4], outputs.score_gradient[4]];
    let subgraph = graph.subgraph(&selected).unwrap();
    let input = ordinary();
    let compiled = subgraph
        .graph
        .compile(&subgraph.project_inputs(&input).unwrap())
        .unwrap();
    compiled.circuit.check().unwrap();
    println!(
        "attention row1 probability/VJP closure: nodes={} wires={} linear={} mul={} bytes={}",
        subgraph.graph.nodes.len(),
        compiled.circuit.program.wires,
        compiled.circuit.program.linear.len(),
        compiled.circuit.program.mul.len(),
        compiled.circuit.program.byte_queries.len()
    );
    for word in compiled
        .input_words
        .iter()
        .chain(&compiled.output_words)
        .chain(compiled.node_words.iter().step_by(61))
    {
        let mut changed = compiled.circuit.clone();
        let raw = changed.witness[word.raw].into_bigint().0[0] as u32 ^ 0x10000;
        changed.witness[word.raw] = B::from(raw);
        for (shift, &bit) in word.bits.iter().enumerate() {
            changed.witness[bit] = B::from(raw >> shift & 1);
        }
        assert!(
            changed.check().is_err(),
            "unbound attention word {}",
            word.raw
        );
    }
    let mut changed_input = input.clone();
    changed_input[..16].fill((-0.25f32).to_bits());
    changed_input[16..].fill(0.5f32.to_bits());
    let second = subgraph
        .graph
        .compile(&subgraph.project_inputs(&changed_input).unwrap())
        .unwrap();
    assert_eq!(compiled.circuit.program, second.circuit.program);
    assert_ne!(compiled.circuit.witness, second.circuit.witness);
    let stride = (compiled.circuit.program.byte_queries.len() / 8).max(1);
    for &wire in compiled
        .circuit
        .program
        .byte_queries
        .iter()
        .step_by(stride)
        .take(8)
    {
        let mut changed = compiled.circuit.clone();
        changed.witness[wire] += B::one();
        assert!(changed.check().is_err());
    }
}

#[test]
#[ignore = "requires MARIN_TINY_NATIVE_ATTENTION_CASES from capture_native_attention.py"]
fn attention_matches_unchanged_native_probability_and_vjp_objects() {
    let path =
        std::env::var_os("MARIN_TINY_NATIVE_ATTENTION_CASES").expect("native attention capture");
    let capture: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(
        capture["status"],
        "captured_from_unchanged_frozen_native_objects"
    );
    assert_eq!(capture["canonical_reference_modified"], false);
    let manifest: serde_json::Value =
        serde_json::from_str(zkml_reduction::private_training::tiny_transformer::ARTIFACTS)
            .unwrap();
    assert_eq!(
        capture["profile_sha256"],
        manifest["reference_profile_sha256"]
    );
    assert_eq!(capture["objects"].as_object().unwrap().len(), 11);
    for (name, digest) in capture["objects"].as_object().unwrap() {
        assert_eq!(digest, &manifest["native_object_sha256"][name]);
    }
    let (graph, _) = attention::recipe();
    let cases = capture["cases"].as_array().unwrap();
    assert!(cases.len() >= 142);
    for (index, case) in cases.iter().enumerate() {
        let input = case["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        let expected = case["expected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        let values = graph.eval(&input).unwrap();
        for (position, (&node, &word)) in graph.outputs.iter().zip(&expected).enumerate() {
            assert_eq!(
                values[node], word,
                "native attention case{index} {}, output{position}, node{node}",
                case["name"]
            );
        }
        assert_eq!(expected.len(), 76);
    }
    println!(
        "native attention comparison: {} cases / {} exact output words",
        cases.len(),
        cases.len() * 76
    );
}
