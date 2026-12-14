//! Native head/CE operation checks, not a complete transformer proof.
use ark_ff::One;
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::{fp32_graph::Graph, tiny_transformer_head_loss_graph as head},
};

fn loss_graph() -> (Graph, head::LossOutputs) {
    let mut graph = Graph::new(36);
    let outputs =
        head::append_loss(&mut graph, &(0..32).collect::<Vec<_>>(), &[32, 33, 34, 35]).unwrap();
    graph.outputs = outputs.ordered();
    (graph, outputs)
}

fn head_graph() -> (Graph, head::Outputs) {
    let mut graph = Graph::new(100);
    let outputs = head::append(
        &mut graph,
        &(0..32).collect::<Vec<_>>(),
        &(32..96).collect::<Vec<_>>(),
        &[96, 97, 98, 99],
    )
    .unwrap();
    graph.outputs = outputs.ordered();
    (graph, outputs)
}

#[test]
fn shifted_ce_has_the_native_gradient_schedule_and_masked_last_position() {
    let (graph, outputs) = loss_graph();
    let mut input = vec![0; 32];
    input.extend([0, 1, 2, 3]);
    let values = graph.eval(&input).unwrap();
    assert_eq!(outputs.labels.map(|id| values[id]), [1, 2, 3, 0]);
    let positive = (1f32 / 3f32) / 8f32;
    let negative = positive - (1f32 / 3f32);
    for row in 0..4 {
        for column in 0..8 {
            let expected = if row == 3 {
                0
            } else if column == row + 1 {
                negative.to_bits()
            } else {
                positive.to_bits()
            };
            assert_eq!(values[outputs.logits_grad[row * 8 + column]], expected);
        }
    }
    let original_loss = values[outputs.loss];
    for column in 0..8 {
        input[24 + column] = ((column as f32 - 4.0) * 10.134).to_bits();
    }
    let changed = graph.eval(&input).unwrap();
    assert_eq!(changed[outputs.loss], original_loss);
    assert!(outputs.logits_grad[24..].iter().all(|&id| changed[id] == 0));
}

#[test]
fn raw_label_range_assertions_survive_coordinate_extraction() {
    let (graph, outputs) = loss_graph();
    let subgraph = graph.subgraph(&[outputs.logits_grad[0]]).unwrap();
    let mut input = vec![0; 32];
    input.extend([0, 8, 2, 3]);
    assert!(graph.eval(&input).is_err());
    assert!(subgraph
        .graph
        .eval(&subgraph.project_inputs(&input).unwrap())
        .is_err());
    input[33] = 1f32.to_bits();
    assert!(graph.eval(&input).is_err());
}

#[test]
fn output_head_uses_raw_master_bf16_copy_and_fp32_logits() {
    let (graph, outputs) = head_graph();
    let mut input = vec![1f32.to_bits(); 96];
    input.extend([1, 1, 3, 1]);
    let values = graph.eval(&input).unwrap();
    assert!(outputs
        .logits
        .iter()
        .all(|&id| values[id] == 8f32.to_bits()));
    assert!(outputs
        .hidden_grad
        .iter()
        .all(|&id| values[id] & 0xffff == 0));
    assert!(outputs.hidden_grad[24..].iter().all(|&id| values[id] == 0));
    assert_eq!(outputs.ce.labels.map(|id| values[id]), [1, 3, 1, 1]);
    assert!(head::append(&mut Graph::new(100), &[0; 31], &[0; 64], &[0; 4]).is_err());
}

#[test]
fn a_native_ce_exponential_is_constrained_and_rejects_changed_output() {
    let (graph, outputs) = loss_graph();
    let mut input: Vec<_> = (0..32)
        .map(|i| ((i % 8 - 4) as f32 * 0.137).to_bits())
        .collect();
    input.extend([0, 1, 2, 3]);
    let subgraph = graph.subgraph(&[outputs.exponentials[0]]).unwrap();
    let mut compiled = subgraph
        .graph
        .compile(&subgraph.project_inputs(&input).unwrap())
        .unwrap();
    compiled.circuit.check().unwrap();
    let raw = compiled.output_words[0].raw;
    compiled.circuit.witness[raw] += B::one();
    assert!(compiled.circuit.check().is_err());
}

fn words(case: &serde_json::Value, name: &str) -> Vec<u32> {
    case[name]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_u64().unwrap().try_into().unwrap())
        .collect()
}

fn compare_ce(case: &serde_json::Value, outputs: &head::LossOutputs, values: &[u32]) {
    for (name, ids) in [
        ("logits", outputs.logits.as_slice()),
        ("labels", outputs.labels.as_slice()),
        ("row_max", outputs.row_max.as_slice()),
        ("exponentials", outputs.exponentials.as_slice()),
        ("denominators", outputs.denominators.as_slice()),
        ("target_logits", outputs.target_logits.as_slice()),
        ("row_loss", outputs.row_loss.as_slice()),
        ("logits_grad", outputs.logits_grad.as_slice()),
    ] {
        let actual: Vec<_> = ids.iter().map(|&id| values[id]).collect();
        assert_eq!(actual, words(case, name), "{} {name}", case["name"]);
    }
    assert_eq!(
        values[outputs.loss],
        case["loss"].as_u64().unwrap() as u32,
        "{} loss",
        case["name"]
    );
}

#[test]
#[ignore = "requires TINY_TRANSFORMER_NATIVE_CE_CASES from unchanged native object composition"]
fn head_ce_and_hidden_gradient_match_actual_native_components_bit_for_bit() {
    let filename = std::env::var_os("TINY_TRANSFORMER_NATIVE_CE_CASES").unwrap();
    let capture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(filename).unwrap()).unwrap();
    assert_eq!(
        capture["status"],
        "captured_from_unchanged_frozen_native_ce_objects"
    );
    assert_eq!(capture["canonical_reference_modified"], false);
    let (loss_graph, loss_outputs) = loss_graph();
    for case in capture["cases"].as_array().unwrap() {
        let mut input = words(case, "logits");
        input.extend(words(case, "tokens"));
        let values = loss_graph.eval(&input).unwrap();
        compare_ce(case, &loss_outputs, &values);
    }
    let (graph, outputs) = head_graph();
    for case in capture["head_cases"].as_array().unwrap() {
        let mut input = words(case, "activations");
        input.extend(words(case, "masters"));
        input.extend(words(case, "tokens"));
        let values = graph.eval(&input).unwrap();
        compare_ce(case, &outputs.ce, &values);
        let hidden: Vec<_> = outputs.hidden_grad.iter().map(|&id| values[id]).collect();
        assert_eq!(hidden, words(case, "hidden_grad"));
        let head: Vec<_> = outputs.head_bf16.iter().map(|&id| values[id]).collect();
        assert_eq!(head, words(case, "head_bf16"));
        let master_gradient: Vec<_> = outputs.head_grad.iter().map(|&id| values[id]).collect();
        assert_eq!(master_gradient, words(case, "head_grad"));
    }
    eprintln!(
        "native CE4cases+fullhead2cases match; lossnodes={}; headnodes={}",
        loss_graph.nodes.len(),
        graph.nodes.len()
    );
}
