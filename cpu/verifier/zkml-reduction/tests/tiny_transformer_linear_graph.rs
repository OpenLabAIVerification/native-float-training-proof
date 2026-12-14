use ark_ff::One;
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::{
        fp32_graph::{Fp8Format, Graph, Node, Op},
        tiny_transformer_fp8::cast_hint,
        tiny_transformer_linear_graph::{self as linear, Projection},
    },
};

fn bf16(word: u32) -> u32 {
    word.wrapping_add(0x7fff + ((word >> 16) & 1)) & 0xffff0000
}
fn ftz(word: u32) -> u32 {
    if word & 0x7f800000 == 0 {
        word & 0x80000000
    } else {
        word
    }
}
fn dot(a: &[u32], b: &[u32]) -> u32 {
    a.iter().zip(b).fold(0, |acc, (&x, &y)| {
        ftz(f32::from_bits(ftz(x))
            .mul_add(f32::from_bits(ftz(y)), f32::from_bits(ftz(acc)))
            .to_bits())
    })
}
fn quantized(word: u32, format: Fp8Format) -> u32 {
    cast_hint(format, bf16(word)).unwrap()
}

fn build(projection: Projection) -> (Graph, linear::Forward, linear::Backward, Vec<u32>) {
    let (m, n, k) = projection.dimensions();
    let size = m * k + n * k + m * n + 3;
    let mut g = Graph::new(size);
    let x = (0..m * k).collect::<Vec<_>>();
    let w = (m * k..m * k + n * k).collect::<Vec<_>>();
    let dy = (m * k + n * k..size - 3).collect::<Vec<_>>();
    let f =
        linear::append_forward(&mut g, projection, &x, &w, [size - 3, size - 2, size - 1]).unwrap();
    let b = linear::append_backward(&mut g, &f, &dy).unwrap();
    g.outputs = f
        .output
        .iter()
        .chain(&b.input_gradient)
        .chain(&b.master_gradient)
        .copied()
        .collect();
    let words = (0..m * k)
        .map(|i| bf16(((i as i32 % 17 - 8) as f32 * 0.137).to_bits()))
        .chain((0..n * k).map(|i| ((i as i32 % 23 - 11) as f32 * 0.0137).to_bits()))
        .chain((0..m * n).map(|i| bf16(((i as i32 % 19 - 9) as f32 * 0.0313).to_bits())))
        .chain([1f32.to_bits(); 3])
        .collect();
    (g, f, b, words)
}

#[test]
fn all_seven_projection_maps_have_correct_transposes_quantization_and_rounding() {
    for projection in [
        Projection::Query,
        Projection::Key,
        Projection::Value,
        Projection::AttentionOutput,
        Projection::Gate,
        Projection::Up,
        Projection::Down,
    ] {
        let (g, f, b, words) = build(projection);
        let (m, n, k) = projection.dimensions();
        let values = g.eval(&words).unwrap();
        let x = words[..m * k]
            .iter()
            .map(|&v| quantized(v, Fp8Format::E4M3Fn))
            .collect::<Vec<_>>();
        let w = words[m * k..m * k + n * k]
            .iter()
            .map(|&v| quantized(v, Fp8Format::E4M3Fn))
            .collect::<Vec<_>>();
        let dy = words[m * k + n * k..words.len() - 3]
            .iter()
            .map(|&v| quantized(v, Fp8Format::E5M2))
            .collect::<Vec<_>>();
        for row in 0..m {
            for column in 0..n {
                assert_eq!(
                    values[f.output[row * n + column]],
                    bf16(ftz(bf16(dot(
                        &x[row * k..(row + 1) * k],
                        &w[column * k..(column + 1) * k]
                    )))),
                    "forward {projection:?}"
                );
            }
        }
        for row in 0..m {
            for column in 0..k {
                let right = (0..n)
                    .map(|feature| w[feature * k + column])
                    .collect::<Vec<_>>();
                assert_eq!(
                    values[b.input_gradient[row * k + column]],
                    bf16(ftz(bf16(dot(&dy[row * n..(row + 1) * n], &right)))),
                    "dx {projection:?}"
                );
            }
        }
        for row in 0..n {
            for column in 0..k {
                let left = (0..m)
                    .map(|position| dy[position * n + row])
                    .collect::<Vec<_>>();
                let right = (0..m)
                    .map(|position| x[position * k + column])
                    .collect::<Vec<_>>();
                assert_eq!(
                    values[b.master_gradient[row * k + column]],
                    bf16(ftz(bf16(dot(&left, &right)))),
                    "dw {projection:?}"
                );
            }
        }
    }
}

#[test]
fn fresh_scales_and_shape_are_enforced_in_extracted_output() {
    let (graph, f, _, words) = build(Projection::Query);
    let sub = graph.subgraph(&[f.output[0]]).unwrap();
    let mut bad = words;
    bad[graph.input_len - 3] = 2f32.to_bits();
    assert!(sub.graph.eval(&sub.project_inputs(&bad).unwrap()).is_err());
    let mut graph = Graph::new(2);
    assert!(linear::append_forward(&mut graph, Projection::Down, &[0], &[1], [0, 0, 0]).is_err());
}

#[test]
fn every_projection_shares_one_reciprocal_per_tensor_quantizer() {
    for projection in [
        Projection::Query,
        Projection::Key,
        Projection::Value,
        Projection::AttentionOutput,
        Projection::Gate,
        Projection::Up,
        Projection::Down,
    ] {
        let (graph, _, _, words) = build(projection);
        assert_eq!(
            graph
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::Operation { op: Op::Div, .. }))
                .count(),
            3,
            "{projection:?}: input, weight and incoming-gradient quantizers"
        );
        graph.eval(&words).unwrap();
    }
}

#[test]
fn a_real_projection_coordinate_circuit_rejects_changed_claims() {
    let (graph, f, _, words) = build(Projection::Query);
    let sub = graph.subgraph(&[f.output[0]]).unwrap();
    let c = sub
        .graph
        .compile(&sub.project_inputs(&words).unwrap())
        .unwrap();
    c.circuit.check().unwrap();
    let mut bad = c.circuit.clone();
    bad.witness[c.output_words[0].raw] += B::one();
    assert!(bad.check().is_err());
}
