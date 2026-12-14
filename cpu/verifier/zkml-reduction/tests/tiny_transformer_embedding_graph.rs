use ark_ff::One;
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::{fp32_graph::Graph, tiny_transformer_embedding_graph as embedding},
};

fn inputs(tokens: [u32; 4]) -> Vec<u32> {
    tokens
        .into_iter()
        .chain((0..64).map(|i| (i as f32 / 128.0 - 0.2).to_bits()))
        .collect()
}

fn scatter_recipe() -> (Graph, Vec<usize>) {
    let mut graph = Graph::new(36);
    let output =
        embedding::append_backward(&mut graph, &[0, 1, 2, 3], &std::array::from_fn(|i| 4 + i))
            .unwrap();
    graph.outputs = output.clone();
    (graph, output)
}
fn scatter_input(tokens: [u32; 4], updates: Vec<u32>) -> Vec<u32> {
    assert_eq!(updates.len(), 32);
    tokens.into_iter().chain(updates).collect()
}

#[test]
fn scatter_repeats_use_sequence_order_and_bf16_round_each_matching_add() {
    let (graph, output) = scatter_recipe();
    let updates = [
        vec![1f32.to_bits(); 8],
        vec![(1f32 / 256.).to_bits(); 16],
        vec![0; 8],
    ]
    .concat();
    let values = graph.eval(&scatter_input([1, 1, 1, 1], updates)).unwrap();
    for row in 0..8 {
        for column in 0..8 {
            assert_eq!(
                values[output[row * 8 + column]],
                if row == 1 { 1f32.to_bits() } else { 0 }
            );
        }
    }
    assert_ne!(
        1f32.to_bits(),
        bf16((1f32 + 1. / 256. + 1. / 256.).to_bits())
    );
    let ordinary = (0..32)
        .map(|i| ((i as f32 - 16.) / 64.).to_bits())
        .collect::<Vec<_>>();
    let values = graph
        .eval(&scatter_input([0, 1, 2, 3], ordinary.clone()))
        .unwrap();
    for position in 0..4 {
        for column in 0..8 {
            assert_eq!(
                values[output[position * 8 + column]],
                bf16(ordinary[position * 8 + column])
            );
        }
    }
}

#[test]
fn scatter_ftz_and_unmatched_updates_preserve_native_zero_signs() {
    let (graph, output) = scatter_recipe();
    let updates = [
        vec![0x8081_0000; 8],
        vec![0x0080_0000; 8],
        vec![1f32.to_bits(); 8],
        vec![(-1f32).to_bits(); 8],
    ]
    .concat();
    let values = graph.eval(&scatter_input([1, 1, 0, 0], updates)).unwrap();
    // Two normal updates cancel to a negative FP32 subnormal, which FZ makes
    // -0. Later positions target another token and must not replace it by +0.
    assert!(output[8..16].iter().all(|&id| values[id] == 0x8000_0000));
    let updates = [
        0,
        0x8000_0000,
        1,
        0x8000_0001,
        0x007f_0000,
        0x807f_0000,
        0x0080_0000,
        0x8080_0000,
    ]
    .repeat(4);
    let values = graph.eval(&scatter_input([7, 7, 7, 7], updates)).unwrap();
    assert!(output[..56].iter().all(|&id| values[id] == 0));
    assert!(output[56..62].iter().all(|&id| values[id] == 0));
}

#[test]
fn scatter_range_guards_survive_pruning_and_node_validation() {
    let (graph, output) = scatter_recipe();
    let sub = graph.subgraph(&[output[8]]).unwrap();
    use zkml_reduction::private_training::fp32_graph::{NativeUnary, Node, native_unary_hint};
    assert_eq!(
        sub.graph
            .nodes
            .iter()
            .filter(|node| matches!(
                node,
                Node::NativeUnary {
                    op: NativeUnary::TokenId3Bits,
                    ..
                }
            ))
            .count(),
        4
    );
    for raw in 0..8 {
        assert_eq!(
            native_unary_hint(NativeUnary::TokenId3Bits, raw).unwrap(),
            raw
        );
    }
    for raw in [8, 255, 0x8000_0000, 0x3f80_0000] {
        assert!(native_unary_hint(NativeUnary::TokenId3Bits, raw).is_err());
    }
    for position in 0..4 {
        for invalid in [8, 255, 0x8000_0000, u32::MAX] {
            let mut tokens = [1, 1, 3, 1];
            tokens[position] = invalid;
            let all = scatter_input(tokens, vec![0; 32]);
            assert!(graph.eval(&all).is_err());
            assert!(sub.graph.eval(&sub.project_inputs(&all).unwrap()).is_err());
        }
    }
    let mut invalid_graph = Graph::new(36);
    let mut incoming = std::array::from_fn(|i| 4 + i);
    incoming[31] = usize::MAX;
    assert!(embedding::append_backward(&mut invalid_graph, &[0, 1, 2, 3], &incoming).is_err());
}

#[test]
fn scatter_actual_arithmetic_rejects_changed_ids_gradients_and_private_shape_changes() {
    use ark_ff::PrimeField;
    let (graph, output) = scatter_recipe();
    let sub = graph.subgraph(&[output[8]]).unwrap();
    let all = scatter_input(
        [1, 1, 3, 1],
        (0..32).map(|i| ((i as f32 - 8.) / 64.).to_bits()).collect(),
    );
    let first = sub
        .graph
        .compile(&sub.project_inputs(&all).unwrap())
        .unwrap();
    first.circuit.check().unwrap();
    let other = scatter_input([7, 0, 7, 6], vec![0.125f32.to_bits(); 32]);
    let second = sub
        .graph
        .compile(&sub.project_inputs(&other).unwrap())
        .unwrap();
    assert_eq!(first.circuit.program, second.circuit.program);
    let bound_inputs = first
        .input_words
        .iter()
        .zip(&sub.input_indices)
        .filter(|(_, original)| **original < 4 || all[(**original - 4) / 8] == 1)
        .map(|(word, _)| word);
    for word in bound_inputs
        .chain(&first.output_words)
        .chain(first.node_words.iter().step_by(43))
    {
        let mut bad = first.circuit.clone();
        let raw = bad.witness[word.raw].into_bigint().0[0] as u32 ^ 1;
        bad.witness[word.raw] = B::from(raw);
        for (shift, &wire) in word.bits.iter().enumerate() {
            bad.witness[wire] = B::from(raw >> shift & 1);
        }
        assert!(bad.check().is_err(), "unbound scatter word {}", word.raw);
    }
    println!(
        "embedding scalar scatter closure nodes={} wires={} linear={} mul={} bytes={}",
        sub.graph.nodes.len(),
        first.circuit.program.wires,
        first.circuit.program.linear.len(),
        first.circuit.program.mul.len(),
        first.circuit.program.byte_queries.len()
    );
}

#[test]
#[ignore = "requires MARIN_TINY_NATIVE_EMBEDDING_CASES from capture_native_embedding.py"]
fn scatter_matches_the_unchanged_native_embedding_kernel() {
    let path =
        std::env::var_os("MARIN_TINY_NATIVE_EMBEDDING_CASES").expect("native embedding cases");
    let capture: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(
        capture["status"],
        "captured_from_unchanged_frozen_native_object"
    );
    assert_eq!(capture["canonical_reference_modified"], false);
    let manifest: serde_json::Value =
        serde_json::from_str(zkml_reduction::private_training::tiny_transformer::ARTIFACTS)
            .unwrap();
    assert_eq!(
        capture["profile_sha256"],
        manifest["reference_profile_sha256"]
    );
    assert_eq!(
        capture["object_sha256"],
        manifest["native_object_sha256"][capture["object"].as_str().unwrap()]
    );
    let (graph, output) = scatter_recipe();
    let cases = capture["cases"].as_array().unwrap();
    assert!(cases.len() >= 138);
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
        assert_eq!(
            output.iter().map(|&id| values[id]).collect::<Vec<_>>(),
            expected,
            "native scatter case{index} {}",
            case["name"]
        );
    }
    println!(
        "native scatter comparison: {} cases / {} gradient words",
        cases.len(),
        cases.len() * 64
    );
}

fn bf16(raw: u32) -> u32 {
    raw.wrapping_add(0x7fff + ((raw >> 16) & 1)) & 0xffff0000
}

#[test]
fn gather_keeps_positions_repeats_and_native_bf16_rounding() {
    let (graph, outputs) = embedding::recipe();
    for tokens in [[0, 1, 2, 3], [1, 1, 3, 1], [7, 0, 7, 6]] {
        let words = inputs(tokens);
        let values = graph.eval(&words).unwrap();
        for (position, &token) in tokens.iter().enumerate() {
            for column in 0..8 {
                assert_eq!(
                    values[outputs.activations[position * 8 + column]],
                    bf16(words[4 + token as usize * 8 + column])
                );
            }
            assert_eq!(values[outputs.labels[position]], tokens[(position + 1) % 4]);
        }
    }
}

#[test]
fn range_check_survives_single_coordinate_extraction() {
    let (graph, outputs) = embedding::recipe();
    let sub = graph.subgraph(&[outputs.activations[8]]).unwrap();
    let label = graph.subgraph(&[outputs.labels[0]]).unwrap();
    for invalid in [8, 128256, u32::MAX, 1f32.to_bits()] {
        let words = inputs([0, invalid, 2, 3]);
        assert!(graph.eval(&words).is_err());
        assert!(
            sub.graph
                .eval(&sub.project_inputs(&words).unwrap())
                .is_err()
        );
        assert!(
            label
                .graph
                .eval(&label.project_inputs(&words).unwrap())
                .is_err()
        );
    }
}

#[test]
fn arithmetic_program_is_input_independent_and_rejects_altered_output() {
    use zkml_reduction::private_training::fp32_graph::NativeUnary;
    // Frozen pre-TokenId3Bits digest vectors for one-input/one-unary graphs.
    // New tag3 must not alter the three existing op policies or digest bytes.
    for (op, expected) in [
        (
            NativeUnary::FloorSmall,
            "89bddb6258811aac3ba9eedd779c54d54acaaa4c6d99d962ff1c5f98ba36fa9e",
        ),
        (
            NativeUnary::MantissaHalf,
            "b990ef26a8f3ff166930f6530498c88e760437f7386b195a079ac34cc335d4d0",
        ),
        (
            NativeUnary::ExponentAsFloat,
            "74ef6e06d8bdf4b1a5a8601b859181963555cc969dca8cec0c43f3450da487dd",
        ),
    ] {
        let mut fixture = Graph::new(1);
        let output = fixture.native_unary(op, 0);
        fixture.outputs = vec![output];
        assert_eq!(
            fixture
                .digest()
                .unwrap()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
            expected
        );
    }
    let mut fixture = Graph::new(1);
    let output = fixture.native_unary(NativeUnary::TokenId3Bits, 0);
    fixture.outputs = vec![output];
    assert_ne!(
        fixture
            .digest()
            .unwrap()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>(),
        "d79d636d7f4bb3933da14875ebeb02c63ffb5c38a3137de615fe3109587385db"
    );
    let (graph, outputs) = embedding::recipe();
    // One selected coordinate exercises range, selection, and the BF16 cast
    // without compiling the identical checks for every other output.
    let sub = graph.subgraph(&[outputs.activations[0]]).unwrap();
    let a = sub
        .graph
        .compile(&sub.project_inputs(&inputs([1, 1, 3, 1])).unwrap())
        .unwrap();
    let b = sub
        .graph
        .compile(&sub.project_inputs(&inputs([7, 0, 7, 6])).unwrap())
        .unwrap();
    a.circuit.check().unwrap();
    b.circuit.check().unwrap();
    assert_eq!(a.circuit.program, b.circuit.program);
    let mut bad = a.circuit.clone();
    bad.witness[a.output_words[0].raw] += B::one();
    assert!(bad.check().is_err());
}
