//! Fresh metadata graph constraints and unchanged-native differential checks.
use ark_ff::One;
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::{
        fp32_graph::Graph,
        tiny_transformer_linear_graph::Projection,
        tiny_transformer_metadata_graph::{self as metadata, Mode},
    },
};

fn build(mode: Mode) -> (Graph, metadata::Outputs) {
    let (input_words, weight_words, dy_words) = match mode {
        Mode::Active(p) => {
            let (m, n, k) = p.dimensions();
            (m * k, n * k, m * n)
        }
        Mode::InactiveHead => (0, 0, 0),
    };
    let input_end = metadata::STATE_WORDS + input_words;
    let weight_end = input_end + weight_words;
    let dy_end = weight_end + dy_words;
    let mut graph = Graph::new(dy_end);
    let output = metadata::append(
        &mut graph,
        &(0..metadata::STATE_WORDS).collect::<Vec<_>>(),
        &(metadata::STATE_WORDS..input_end).collect::<Vec<_>>(),
        &(input_end..weight_end).collect::<Vec<_>>(),
        &(weight_end..dy_end).collect::<Vec<_>>(),
        mode,
    )
    .unwrap();
    graph.outputs = output.overwrite.clone();
    (graph, output)
}

fn fresh(words: usize) -> Vec<u32> {
    let mut input = vec![0; words];
    input[..3].fill(1f32.to_bits());
    input
}

#[test]
fn native_amax_copies_bf16_and_flushes_subnormal_fmax_operands() {
    let (graph, output) = build(Mode::Active(Projection::Query));
    let mut input = fresh(graph.input_len);
    for (i, raw) in input[metadata::STATE_WORDS..].iter_mut().enumerate() {
        *raw = if i % 2 == 0 { 0x0001_0000 } else { 0x807f_0000 };
    }
    let values = graph.eval(&input).unwrap();
    assert_eq!(output.amax.map(|id| values[id]), [0; 3]);
    input[metadata::STATE_WORDS] = 0xbf80_8001; // BF16 nearest rounds to -1.0078125
    input[metadata::STATE_WORDS + 32] = (-9f32).to_bits(); // kernel source
    input[metadata::STATE_WORDS + 96] = 0x3f80_8000; // dy BF16 tie rounds to +1
    let values = graph.eval(&input).unwrap();
    assert_eq!(
        output.amax.map(|id| values[id]),
        [0x3f81_0000, 0x3f80_0000, 9f32.to_bits()]
    );
    assert_eq!(output.scales.map(|id| values[id]), [1f32.to_bits(); 3]);
    for (index, &offset) in metadata::HISTORY_OFFSETS.iter().enumerate() {
        assert_eq!(values[output.overwrite[offset]], values[output.amax[index]]);
        assert!(output.overwrite[offset + 1..offset + 1024]
            .iter()
            .all(|&id| values[id] == 0));
    }
}

#[test]
fn all_raw_fresh_words_are_checked_and_scale_extraction_retains_old_history() {
    let (graph, output) = build(Mode::Active(Projection::Query));
    let mut input = fresh(graph.input_len);
    for index in [0, 1, 2, 3, 4, 1026, 1027, 1028, 2050, 2051, 2052, 3074] {
        input[index] = if index < 3 { 0x3f80_0001 } else { 0x8000_0000 };
        assert!(graph.eval(&input).is_err(), "index={index}");
        input[index] = if index < 3 { 1f32.to_bits() } else { 0 };
    }
    for history in 0..3 {
        let extracted = graph.subgraph(&[output.scales[history]]).unwrap();
        for position in [0, 1, 511, 1023] {
            let index = metadata::HISTORY_OFFSETS[history] + position;
            input[index] = 1f32.to_bits();
            assert!(extracted
                .graph
                .eval(&extracted.project_inputs(&input).unwrap())
                .is_err());
            input[index] = 0;
        }
    }
}

#[test]
fn inactive_untied_head_overwrites_every_scale_and_history_with_zero() {
    let (graph, output) = build(Mode::InactiveHead);
    let input = fresh(graph.input_len);
    let values = graph.eval(&input).unwrap();
    assert_eq!(output.overwrite.len(), 3075);
    assert!(output.overwrite.iter().all(|&id| values[id] == 0));
    let mut changed = input;
    changed[2052] = 0x8000_0000;
    assert!(graph.eval(&changed).is_err());
}

#[test]
fn current_amax_has_real_constraints_and_rejects_an_altered_output() {
    let (graph, output) = build(Mode::Active(Projection::Query));
    let mut input = fresh(graph.input_len);
    for (i, raw) in input[metadata::STATE_WORDS..].iter_mut().enumerate() {
        *raw = ((i as f32 - 32f32) * 0.01713).to_bits();
    }
    let subgraph = graph.subgraph(&[output.amax[0]]).unwrap();
    let mut compiled = subgraph
        .graph
        .compile(&subgraph.project_inputs(&input).unwrap())
        .unwrap();
    compiled.circuit.check().unwrap();
    eprintln!(
        "metadata amax closure: nodes={}, linear={}, mul={}, bytes={}",
        subgraph.graph.nodes.len(),
        compiled.circuit.program.linear.len(),
        compiled.circuit.program.mul.len(),
        compiled.circuit.program.byte_queries.len()
    );
    compiled.circuit.witness[compiled.output_words[0].raw] += B::one();
    assert!(compiled.circuit.check().is_err());
}

#[test]
fn public_profile_shapes_are_enforced() {
    let mut graph = Graph::new(3300);
    let state: Vec<_> = (0..3075).collect();
    let source: Vec<_> = (3075..3107).collect();
    let weight: Vec<_> = (3107..3171).collect();
    assert!(metadata::append(
        &mut graph,
        &state,
        &source,
        &weight,
        &source,
        Mode::Active(Projection::Down)
    )
    .is_err());
    assert!(metadata::append(&mut graph, &state, &source, &[], &[], Mode::InactiveHead).is_err());
}

fn words(value: &serde_json::Value, field: &str) -> Vec<u32> {
    value[field]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
#[ignore = "requires unchanged original native-object capture"]
fn metadata_matches_original_native_objects_and_recoverable_canonical_anchors() {
    let path = std::env::var_os("TINY_TRANSFORMER_NATIVE_METADATA_CASES").unwrap();
    let capture: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(
        capture["status"],
        "captured_from_unchanged_frozen_native_metadata_objects"
    );
    assert_eq!(capture["canonical_reference_modified"], false);
    assert_eq!(capture["inactive_head_both_fixtures_all_zero"], true);
    for case in capture["cases"].as_array().unwrap() {
        let projection = match case["projection"].as_str().unwrap() {
            "query" => Projection::Query,
            "key" => Projection::Key,
            "value" => Projection::Value,
            "attention_output" => Projection::AttentionOutput,
            "gate" => Projection::Gate,
            "up" => Projection::Up,
            "down" => Projection::Down,
            _ => panic!("projection"),
        };
        let (graph, output) = build(Mode::Active(projection));
        let mut input = fresh(metadata::STATE_WORDS);
        input.extend(words(case, "input"));
        input.extend(words(case, "weight"));
        input.extend(words(case, "dy"));
        let values = graph.eval(&input).unwrap();
        let actual: Vec<_> = output.overwrite.iter().map(|&id| values[id]).collect();
        assert_eq!(actual, words(case, "overwrite"), "{}", case["name"]);
        assert_eq!(
            output.amax.map(|id| values[id]).to_vec(),
            words(case, "amax")
        );
    }
    eprintln!("native metadata {}cases ({}words each), canonical kernel14/input6 anchors, inactive head bothfixtures match",
              capture["cases"].as_array().unwrap().len(), metadata::STATE_WORDS);
}
