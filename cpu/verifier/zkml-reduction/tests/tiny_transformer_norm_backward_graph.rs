//! Native RMS VJP graph and original-object differential checks, not proofs.
use ark_ff::One;
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::{
        fp32_graph::Graph,
        tiny_transformer_norm_backward_graph::{self as backward, Kind},
        tiny_transformer_norm_graph as norm,
    },
};

fn build(mode: &str, kind: Kind) -> (Graph, norm::Outputs, backward::Outputs) {
    let source_words = if mode == "residual" { 64 } else { 32 };
    let has_skip = kind != Kind::Final;
    let mut graph = Graph::new(source_words + 8 + 32 + if has_skip { 32 } else { 0 });
    let input: Vec<_> = (0..32).collect();
    let gain: Vec<_> = (source_words..source_words + 8).collect();
    let forward = match mode {
        "residual" => {
            norm::append_residual(&mut graph, &input, &(32..64).collect::<Vec<_>>(), &gain)
        }
        "fp32" => norm::append_fp32(&mut graph, &input, &gain),
        "bf16" => norm::append(&mut graph, &input, &gain),
        _ => panic!("mode"),
    }
    .unwrap();
    let dy: Vec<_> = (source_words + 8..source_words + 40).collect();
    let skip: Vec<_> = (source_words + 40..source_words + 72).collect();
    let out = backward::append(
        &mut graph,
        &forward,
        &dy,
        kind,
        has_skip.then_some(skip.as_slice()),
    )
    .unwrap();
    graph.outputs = out.ordered();
    (graph, forward, out)
}

#[test]
fn gain_vjp_rounds_every_product_and_each_of_the_four_additions_to_bf16() {
    let (graph, forward, output) = build("bf16", Kind::Final);
    let mut input = vec![1f32.to_bits(); 40];
    let mut dy = vec![0; 32];
    for (row, value) in [1f32, 1f32 / 256f32, 1f32 / 256f32, -1f32]
        .into_iter()
        .enumerate()
    {
        dy[row * 8] = value.to_bits();
    }
    input.extend(dy);
    let values = graph.eval(&input).unwrap();
    assert!(
        forward
            .normalized_bf16
            .iter()
            .all(|&id| values[id] == 1f32.to_bits())
    );
    assert_eq!(values[output.dgain[0]], 0);
    let incorrectly_accumulated_fp32 = 1f32 + 1f32 / 256f32 + 1f32 / 256f32 - 1f32;
    assert_ne!(
        values[output.dgain[0]],
        incorrectly_accumulated_fp32.to_bits()
    );
}

#[test]
fn post_attention_vjp_uses_the_unrounded_fp32_residual_and_separate_skip_rounding() {
    let (graph, forward, output) = build("residual", Kind::PostAttention);
    let mut input = vec![1f32.to_bits(); 32];
    let mut right = vec![0; 32];
    right[0] = (1f32 / 1024f32).to_bits();
    input.extend(right);
    input.extend([1f32.to_bits(); 8]);
    let mut dy = vec![0; 32];
    dy[0] = 1f32.to_bits();
    input.extend(dy);
    input.extend([0x3f80_8000; 32]); // skip BF16 tie rounds to +1 before adding
    let values = graph.eval(&input).unwrap();
    assert_eq!(
        values[forward.input_fp32[0]],
        (1f32 + 1f32 / 1024f32).to_bits()
    );
    assert_eq!(values[output.row_dot[0]], values[forward.input_fp32[0]]);
    assert_ne!(values[output.row_dot[0]] & 0xffff, 0);
    assert!(
        output
            .rms_dx
            .iter()
            .chain(&output.dx)
            .chain(&output.dgain)
            .all(|&id| values[id] & 0xffff == 0)
    );
}

#[test]
fn zero_dy_leaves_the_separately_bf16_copied_skip_and_zero_gain_gradient() {
    let (graph, _, output) = build("bf16", Kind::Input);
    let mut input = vec![1f32.to_bits(); 40];
    input.extend([0; 32]);
    input.extend([0x3f80_8000; 32]);
    let values = graph.eval(&input).unwrap();
    assert!(
        output
            .dgain
            .iter()
            .chain(&output.rms_dx)
            .all(|&id| values[id] == 0)
    );
    assert!(output.dx.iter().all(|&id| values[id] == 1f32.to_bits()));
}

#[test]
fn gain_gradient_is_constrained_and_rejects_a_changed_word() {
    let (graph, _, output) = build("bf16", Kind::Final);
    let input: Vec<_> = (0..72)
        .map(|i| (0.13f32 + (i % 8) as f32 * 0.07).to_bits())
        .collect();
    let subgraph = graph.subgraph(&[output.dgain[0]]).unwrap();
    let mut compiled = subgraph
        .graph
        .compile(&subgraph.project_inputs(&input).unwrap())
        .unwrap();
    compiled.circuit.check().unwrap();
    let raw = compiled.output_words[0].raw;
    compiled.circuit.witness[raw] += B::one();
    assert!(compiled.circuit.check().is_err());
}

#[test]
fn vjp_kind_and_skip_shape_are_fixed_by_the_approved_call() {
    let (mut graph, forward, _) = build("bf16", Kind::Final);
    let dy: Vec<_> = (40..72).collect();
    assert!(backward::append(&mut graph, &forward, &dy, Kind::Input, None).is_err());
    assert!(
        backward::append(
            &mut graph,
            &forward,
            &dy,
            Kind::PostAttention,
            Some(&dy[..31])
        )
        .is_err()
    );
    assert!(backward::append(&mut graph, &forward, &dy, Kind::Final, Some(&dy)).is_err());
    assert!(backward::append(&mut graph, &forward, &dy[..31], Kind::Final, None).is_err());
}

fn words(case: &serde_json::Value, name: &str) -> Vec<u32> {
    case[name]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap().try_into().unwrap())
        .collect()
}

#[test]
#[ignore = "requires TINY_TRANSFORMER_NATIVE_RMS_VJP_CASES from unchanged native objects"]
fn all_three_native_rms_vjps_match_original_objects_and_saved_forward_values() {
    let filename = std::env::var_os("TINY_TRANSFORMER_NATIVE_RMS_VJP_CASES").unwrap();
    let capture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(filename).unwrap()).unwrap();
    assert_eq!(
        capture["status"],
        "captured_from_unchanged_frozen_native_rms_vjp_objects"
    );
    let cases = capture["cases"].as_array().unwrap();
    assert!(cases.len() >= 18);
    for case in cases {
        let forward_case = &case["forward"];
        let mode = forward_case["mode"].as_str().unwrap();
        let kind = match case["kind"].as_str().unwrap() {
            "Input" => Kind::Input,
            "PostAttention" => Kind::PostAttention,
            "Final" => Kind::Final,
            _ => panic!("kind"),
        };
        let (graph, forward, output) = build(mode, kind);
        let mut input = words(forward_case, "input");
        if mode == "residual" {
            input.extend(words(forward_case, "right"));
        }
        input.extend(words(forward_case, "gain"));
        input.extend(words(case, "dy"));
        if kind != Kind::Final {
            input.extend(words(case, "skip"));
        }
        let values = graph.eval(&input).unwrap();
        for (name, ids, expected_case) in [
            ("inverse_rms", forward.inverse_rms.as_slice(), forward_case),
            (
                "normalized_bf16",
                forward.normalized_bf16.as_slice(),
                forward_case,
            ),
            ("row_dot", output.row_dot.as_slice(), case),
            ("inverse_variance", output.inverse_variance.as_slice(), case),
            ("rms_dx", output.rms_dx.as_slice(), case),
            ("dx", output.dx.as_slice(), case),
            ("dgain", output.dgain.as_slice(), case),
        ] {
            let actual: Vec<_> = ids.iter().map(|&id| values[id]).collect();
            assert_eq!(
                actual,
                words(expected_case, name),
                "{} {name}",
                case["name"]
            );
        }
    }
    eprintln!(
        "all {} native RMS VJP cases match input/post/final dx and gain gradients",
        cases.len()
    );
}
