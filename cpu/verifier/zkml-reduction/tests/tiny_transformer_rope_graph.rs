//! Differential native unit evidence and arithmetic constraints, not proof acceptance.
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::{
        fp32_graph::Graph,
        tiny_transformer_rope_graph::{self as rope, Backward, Forward},
    },
};
fn graph() -> (Graph, Forward, Backward) {
    let mut graph = Graph::new(128);
    let q: Vec<_> = (0..32).collect();
    let k: Vec<_> = (32..64).collect();
    let gq: Vec<_> = (64..96).collect();
    let gk: Vec<_> = (96..128).collect();
    let forward = rope::append_forward(&mut graph, &q, &k).unwrap();
    let backward = rope::append_backward(&mut graph, &forward, &gq, &gk).unwrap();
    graph.outputs = forward
        .q_rot_scaled
        .iter()
        .chain(&forward.k_rot)
        .chain(&backward.dq32)
        .chain(&backward.dk32)
        .copied()
        .collect();
    (graph, forward, backward)
}
#[test]
fn position_zero_and_query_scale_boundaries() {
    let (g, f, b) = graph();
    let input = vec![0x3f80_0000; 128];
    let values = g.eval(&input).unwrap();
    for feature in 0..8 {
        assert_eq!(values[f.q_rot_bf16[feature]], 0x3f80_0000);
        assert_eq!(values[f.q_rot_scaled[feature]], rope::QUERY_SCALE_BITS);
        assert_eq!(values[f.k_rot[feature]], 0x3f80_0000);
        assert_eq!(values[b.dq32[feature]], rope::QUERY_SCALE_BITS);
        assert_eq!(values[b.dk32[feature]], 0x3f80_0000);
    }
    assert_eq!(&rope::SINE_BF16[..8], &[0; 8]);
    assert_eq!(&rope::COSINE_BF16[..8], &[0x3f80_0000; 8]);
    let mut invalid = Graph::new(128);
    assert!(rope::append_forward(&mut invalid, &[0; 31], &[32; 32]).is_err());
    assert!(rope::append_forward(&mut invalid, &[128; 32], &[32; 32]).is_err());
}
#[test]
fn private_rotary_cotangent_is_constrained() {
    let (g, _, b) = graph();
    let mut input = vec![0x3f80_0000; 128];
    input[64 + 8] = 0x3f80_0001;
    input[64 + 12] = 0xbf02_0000;
    let values = g.eval(&input).unwrap();
    // One complete private backward coordinate, including its public sine and
    // cosine constants, is enough to check constraint wiring within budget.
    let closure = g.subgraph(&[b.dq32[8]]).unwrap();
    let projected = closure.project_inputs(&input).unwrap();
    let mut compiled = closure.graph.compile(&projected).unwrap();
    compiled.circuit.check().unwrap();
    let out = &compiled.output_words[0];
    let altered = values[b.dq32[8]] ^ 0x0001_0000;
    compiled.circuit.witness[out.raw] = B::from(altered);
    for (i, &wire) in out.bits.iter().enumerate() {
        compiled.circuit.witness[wire] = B::from((altered >> i) & 1);
    }
    assert!(compiled.circuit.check().is_err());
}
fn words(case: &serde_json::Value, name: &str) -> Vec<u32> {
    case[name]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}
#[test]
#[ignore = "requires captured unit calls of unchanged local arm64 native RoPE objects"]
fn forward_and_backward_match_unchanged_native_objects() {
    let path =
        std::env::var_os("MARIN_TINY_NATIVE_ROPE_CASES").expect("set MARIN_TINY_NATIVE_ROPE_CASES");
    let report: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(
        report["status"],
        "captured_from_unchanged_frozen_native_objects"
    );
    assert_eq!(words(&report["public"], "sine_bf16"), rope::SINE_BF16);
    assert_eq!(words(&report["public"], "cosine_bf16"), rope::COSINE_BF16);
    let (g, _, _) = graph();
    for case in report["cases"].as_array().unwrap() {
        let input: Vec<_> = ["q", "k", "grad_q", "grad_k"]
            .iter()
            .flat_map(|key| words(case, key))
            .collect();
        let values = g.eval(&input).unwrap();
        let actual: Vec<_> = g.outputs.iter().map(|&id| values[id]).collect();
        let expected: Vec<_> = ["q_rot_scaled", "k_rot", "dq32", "dk32"]
            .iter()
            .flat_map(|key| words(case, key))
            .collect();
        assert_eq!(actual, expected, "native RoPE case {}", case["name"]);
    }
}
