//! Native SiLU/product VJP checks; no cryptographic proof is generated here.
use ark_ff::One;
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::{
        fp32_graph::{Graph, Node},
        tiny_transformer_mlp_graph as mlp,
    },
};

fn lane_outputs(outputs: &mlp::Outputs, lane: usize) -> [usize; 5] {
    [
        outputs.sigmoid[lane],
        outputs.silu[lane],
        outputs.hidden[lane],
        outputs.gate_gradient[lane],
        outputs.up_gradient[lane],
    ]
}
fn homogeneous(input: [u32; 3]) -> Vec<u32> {
    input.into_iter().flat_map(|word| [word; 64]).collect()
}

#[test]
fn native_mlp_layout_shares_gate_up_and_incoming_across_five_output_families() {
    let (graph, outputs) = mlp::recipe();
    graph.validate().unwrap();
    assert_eq!(graph.input_len, 192);
    assert_eq!(graph.outputs.len(), 320);
    for family in [
        &outputs.sigmoid,
        &outputs.silu,
        &outputs.hidden,
        &outputs.gate_gradient,
        &outputs.up_gradient,
    ] {
        assert_eq!(family.len(), 64);
    }
    for input in [
        [0, 1f32.to_bits(), 1f32.to_bits()],
        [1f32.to_bits(), 2f32.to_bits(), 0.5f32.to_bits()],
        [(-2f32).to_bits(), (-0.5f32).to_bits(), 0.25f32.to_bits()],
        [32f32.to_bits(), 0.5f32.to_bits(), (-1f32).to_bits()],
    ] {
        let values = graph.eval(&homogeneous(input)).unwrap();
        let expected = lane_outputs(&outputs, 0).map(|id| values[id]);
        for lane in 0..64 {
            assert_eq!(lane_outputs(&outputs, lane).map(|id| values[id]), expected);
            assert!(
                lane_outputs(&outputs, lane)
                    .iter()
                    .all(|&id| values[id] & 0xffff == 0)
            );
        }
        if input[0] == 0 {
            assert_eq!(expected, [0.5f32.to_bits(), 0, 0, 0.5f32.to_bits(), 0]);
        }
    }
}

#[test]
fn native_mlp_rejects_bad_shapes_and_missing_operands() {
    let mut graph = Graph::new(192);
    let gate = (0..64).collect::<Vec<_>>();
    let up = (64..128).collect::<Vec<_>>();
    let incoming = (128..192).collect::<Vec<_>>();
    assert!(mlp::append(&mut graph, &gate[..63], &up, &incoming).is_err());
    assert!(mlp::append(&mut graph, &gate, &up[..63], &incoming).is_err());
    assert!(mlp::append(&mut graph, &gate, &up, &incoming[..63]).is_err());
    let mut missing = gate.clone();
    missing[63] = graph.nodes.len();
    assert!(mlp::append(&mut graph, &missing, &up, &incoming).is_err());
}

#[test]
fn finite_exponential_domain_stays_bound_in_each_pruned_output_family() {
    let (graph, outputs) = mlp::recipe();
    for output in lane_outputs(&outputs, 7) {
        let subgraph = graph.subgraph(&[output]).unwrap();
        assert!(subgraph.graph.nodes.iter().any(|node| matches!(
            node,
            Node::NativeUnary {
                op: zkml_reduction::private_training::fp32_graph::NativeUnary::FloorSmall,
                ..
            }
        )));
        for gate in [-80f32, -16.125, -16.0, -8.0, 0.0, 16.0, 32.0, 128.0] {
            let input = homogeneous([gate.to_bits(), 0.5f32.to_bits(), 0.25f32.to_bits()]);
            let projected = subgraph.project_inputs(&input).unwrap();
            assert!(subgraph.graph.eval(&projected).is_ok(), "gate {gate}");
        }
        // The old extra x<=16 premise has been removed. Eager exp(+100)
        // overflows, so finite-result admission must still survive pruning.
        let invalid = homogeneous([(-100f32).to_bits(), 0.5f32.to_bits(), 0.25f32.to_bits()]);
        assert!(
            subgraph
                .graph
                .eval(&subgraph.project_inputs(&invalid).unwrap())
                .is_err()
        );
        for nonfinite in [f32::INFINITY.to_bits(), f32::NAN.to_bits()] {
            let invalid = homogeneous([nonfinite, 0.5f32.to_bits(), 0.25f32.to_bits()]);
            assert!(
                subgraph
                    .graph
                    .eval(&subgraph.project_inputs(&invalid).unwrap())
                    .is_err()
            );
        }
    }
}

#[test]
fn native_mlp_arithmetic_constrains_pruned_intermediates_and_coherent_output_changes() {
    let (graph, outputs) = mlp::recipe();
    let subgraph = graph.subgraph(&lane_outputs(&outputs, 0)).unwrap();
    let input = homogeneous([1.25f32.to_bits(), (-0.5f32).to_bits(), 0.25f32.to_bits()]);
    let projected = subgraph.project_inputs(&input).unwrap();
    let compiled = subgraph.graph.compile(&projected).unwrap();
    compiled.circuit.check().unwrap();
    println!(
        "native MLP scalar closure: graph_nodes={} wires={} linear={} mul={} byte_queries={}",
        subgraph.graph.nodes.len(),
        compiled.circuit.program.wires,
        compiled.circuit.program.linear.len(),
        compiled.circuit.program.mul.len(),
        compiled.circuit.program.byte_queries.len()
    );
    let selected = compiled
        .input_words
        .iter()
        .chain(&compiled.output_words)
        .chain(compiled.node_words.iter().step_by(29));
    for word in selected {
        let mut altered = compiled.circuit.clone();
        let raw = {
            use ark_ff::PrimeField;
            altered.witness[word.raw].into_bigint().0[0] as u32
        } ^ 0x0001_0000;
        // Change the raw word AND every corresponding bit coherently. Failure
        // therefore checks the operation relation, not only bit reconstruction.
        altered.witness[word.raw] = B::from(raw);
        for (shift, &wire) in word.bits.iter().enumerate() {
            altered.witness[wire] = B::from(raw >> shift & 1);
        }
        assert!(
            altered.check().is_err(),
            "unbound native MLP word {}",
            word.raw
        );
    }
    let range_stride = (compiled.circuit.program.byte_queries.len() / 16).max(1);
    for &wire in compiled
        .circuit
        .program
        .byte_queries
        .iter()
        .step_by(range_stride)
        .take(16)
    {
        let mut altered = compiled.circuit.clone();
        altered.witness[wire] += B::one();
        assert!(altered.check().is_err(), "unbound range witness {wire}");
    }
}

#[test]
fn native_mlp_program_shape_does_not_depend_on_gate_values_or_gradients() {
    let (graph, outputs) = mlp::recipe();
    let subgraph = graph.subgraph(&lane_outputs(&outputs, 0)).unwrap();
    let compile = |input| {
        let all = homogeneous(input);
        subgraph
            .graph
            .compile(&subgraph.project_inputs(&all).unwrap())
            .unwrap()
    };
    let a = compile([1.25f32.to_bits(), (-0.5f32).to_bits(), 0.25f32.to_bits()]);
    let b = compile([(-2f32).to_bits(), 2f32.to_bits(), (-1f32).to_bits()]);
    assert_eq!(a.circuit.program, b.circuit.program);
    assert_ne!(a.circuit.witness, b.circuit.witness);
    a.circuit.check().unwrap();
    b.circuit.check().unwrap();
}

/// Captured expected words come from unchanged frozen pointwise machine code,
/// never from the graph evaluator. All64 homogeneous native lanes share them.
#[test]
#[ignore = "requires MARIN_TINY_NATIVE_MLP_CASES from capture_native_mlp.py"]
fn native_mlp_matches_unchanged_cpu_objects_bit_for_bit() {
    let filename = std::env::var_os("MARIN_TINY_NATIVE_MLP_CASES").expect("native MLP cases file");
    let capture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(filename).unwrap()).unwrap();
    assert_eq!(
        capture["status"],
        "captured_from_unchanged_frozen_native_objects"
    );
    assert_eq!(capture["canonical_reference_modified"], false);
    assert_eq!(capture["all_64_positions_receive_same_input"], true);
    let manifest: serde_json::Value =
        serde_json::from_str(zkml_reduction::private_training::tiny_transformer::ARTIFACTS)
            .unwrap();
    assert_eq!(
        capture["profile_sha256"],
        manifest["reference_profile_sha256"]
    );
    assert_eq!(capture["objects"].as_object().unwrap().len(), 3);
    for (name, digest) in capture["objects"].as_object().unwrap() {
        assert_eq!(digest, &manifest["native_object_sha256"][name]);
    }
    let (graph, outputs) = mlp::recipe();
    let subgraph = graph.subgraph(&lane_outputs(&outputs, 0)).unwrap();
    let cases = capture["cases"].as_array().unwrap();
    assert!(cases.len() >= 400);
    for (index, case) in cases.iter().enumerate() {
        let input = case["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| word.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        let expected = case["expected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| word.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        assert_eq!(input.len(), 3);
        assert_eq!(expected.len(), 5);
        assert!(input.iter().all(|word| word & 0xffff == 0));
        let all = homogeneous(input.try_into().unwrap());
        let values = subgraph
            .graph
            .eval(&subgraph.project_inputs(&all).unwrap())
            .unwrap();
        let observed = subgraph
            .graph
            .outputs
            .iter()
            .map(|&id| values[id])
            .collect::<Vec<_>>();
        assert_eq!(
            observed, expected,
            "native MLP case {index}, input {:?}",
            case["input"]
        );
    }
    println!(
        "native MLP comparison: {} cases, {} exact output words",
        cases.len(),
        cases.len() * 5
    );
}
