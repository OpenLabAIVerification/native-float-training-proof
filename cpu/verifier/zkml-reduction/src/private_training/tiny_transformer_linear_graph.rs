//! Seven native FP8 projections, including their incoming-gradient conversion
//! and both matrix VJPs, for the approved fresh-state tiny transformer.
//! The fresh-state proof must authenticate all three scales as +1 and zero
//! history. This graph repeats the +1 scale checks on its actual scale inputs.
//! The separate carried-second entry point receives the scale computed from
//! the old histories; those scales drive every forward and backward quantizer.
use super::{
    fp32_graph::{Error, Fp8Format, Graph, NodeId, Op},
    tiny_transformer_dot_graph::{self as dot, YnnProfile},
    tiny_transformer_fp8::append_quantize_batch,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Query,
    Key,
    Value,
    AttentionOutput,
    Gate,
    Up,
    Down,
}
impl Projection {
    /// Exact native YNN fusion indices: forward, input VJP, master VJP.
    pub fn fusions(self) -> [usize; 3] {
        match self {
            Self::Query => [32, 0, 11],
            Self::Key => [31, 1, 9],
            Self::Value => [29, 2, 7],
            Self::AttentionOutput => [27, 14, 6],
            Self::Gate => [26, 15, 5],
            Self::Up => [25, 17, 4],
            Self::Down => [24, 18, 3],
        }
    }
    pub fn dimensions(self) -> (usize, usize, usize) {
        YnnProfile::for_fusion(self.fusions()[0])
            .unwrap()
            .dimensions()
    }
}

#[derive(Clone, Debug)]
pub struct Forward {
    pub projection: Projection,
    pub input: Vec<NodeId>,
    pub weight: Vec<NodeId>,
    pub quantized_input: Vec<NodeId>,
    /// Row-major output-feature x input-feature, like the FP32 masters.
    pub quantized_weight: Vec<NodeId>,
    pub raw_dot: Vec<NodeId>,
    pub output: Vec<NodeId>,
    /// Native scale order: input, incoming-gradient, kernel.
    pub scales: [NodeId; 3],
}
#[derive(Clone, Debug)]
pub struct Backward {
    pub quantized_incoming: Vec<NodeId>,
    pub input_gradient: Vec<NodeId>,
    /// BF16-rounded local weight gradients, exactly widened for FP32 storage.
    pub master_gradient: Vec<NodeId>,
}

fn multiply(graph: &mut Graph, a: NodeId, b: NodeId) -> NodeId {
    let a = graph.flush(a);
    let b = graph.flush(b);
    let value = graph.operation_simplified(Op::Mul, a, Some(b), None);
    let value = graph.flush(value);
    graph.bf16_cast(value)
}
fn transpose(values: &[NodeId], rows: usize, columns: usize) -> Vec<NodeId> {
    (0..columns)
        .flat_map(|column| (0..rows).map(move |row| values[row * columns + column]))
        .collect()
}
fn dequantize(graph: &mut Graph, values: &[NodeId], a: NodeId, b: NodeId) -> Vec<NodeId> {
    let scale = multiply(graph, a, b);
    values
        .iter()
        .map(|&id| {
            let rounded = graph.bf16_cast(id);
            multiply(graph, rounded, scale)
        })
        .collect()
}

pub fn append_forward(
    graph: &mut Graph,
    projection: Projection,
    input: &[NodeId],
    masters: &[NodeId],
    scales: [NodeId; 3],
) -> Result<Forward, Error> {
    let (m, n, k) = projection.dimensions();
    if input.len() != m * k
        || masters.len() != n * k
        || input
            .iter()
            .chain(masters)
            .chain(&scales)
            .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("tiny FP8 linear forward shape"));
    }
    let one = graph.constant(1f32.to_bits());
    let scales = scales.map(|id| graph.assert_equal(id, one));
    let input = input
        .iter()
        .map(|&id| graph.bf16_cast(id))
        .collect::<Vec<_>>();
    let weight = masters
        .iter()
        .map(|&id| graph.bf16_cast(id))
        .collect::<Vec<_>>();
    let quantized_input = append_quantize_batch(graph, &input, scales[0], Fp8Format::E4M3Fn)?;
    let quantized_weight = append_quantize_batch(graph, &weight, scales[2], Fp8Format::E4M3Fn)?;
    let rhs = transpose(&quantized_weight, n, k);
    let raw_dot = dot::append(
        graph,
        &quantized_input,
        &rhs,
        YnnProfile::for_fusion(projection.fusions()[0]).unwrap(),
    )?;
    let output = dequantize(graph, &raw_dot, scales[0], scales[2]);
    Ok(Forward {
        projection,
        input,
        weight,
        quantized_input,
        quantized_weight,
        raw_dot,
        output,
        scales,
    })
}

/// The carried-second projection, with this step's updated FP32 scales rather
/// than the previous step's stored scales. The metadata graph owns the scale
/// update and its complete old-history dependency. Quantization takes a BF16
/// view of each supplied scale, while dequantization multiplies the FP32 scale
/// pair before casting the product to BF16, exactly as in the native graph.
///
/// `append_backward` reuses this instance's quantized operands and updated
/// incoming-gradient scale, so the scale change affects both matrix VJPs.
pub fn append_forward_carried_second(
    graph: &mut Graph,
    projection: Projection,
    input: &[NodeId],
    masters: &[NodeId],
    updated_scales: [NodeId; 3],
) -> Result<Forward, Error> {
    let (m, n, k) = projection.dimensions();
    if input.len() != m * k
        || masters.len() != n * k
        || input
            .iter()
            .chain(masters)
            .chain(&updated_scales)
            .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("tiny carried-second FP8 linear forward shape"));
    }
    let input = input
        .iter()
        .map(|&id| graph.bf16_cast(id))
        .collect::<Vec<_>>();
    let weight = masters
        .iter()
        .map(|&id| graph.bf16_cast(id))
        .collect::<Vec<_>>();
    let quantized_input =
        append_quantize_batch(graph, &input, updated_scales[0], Fp8Format::E4M3Fn)?;
    let quantized_weight =
        append_quantize_batch(graph, &weight, updated_scales[2], Fp8Format::E4M3Fn)?;
    let rhs = transpose(&quantized_weight, n, k);
    let raw_dot = dot::append(
        graph,
        &quantized_input,
        &rhs,
        YnnProfile::for_fusion(projection.fusions()[0]).unwrap(),
    )?;
    let output = dequantize(graph, &raw_dot, updated_scales[0], updated_scales[2]);
    Ok(Forward {
        projection,
        input,
        weight,
        quantized_input,
        quantized_weight,
        raw_dot,
        output,
        scales: updated_scales,
    })
}

/// Uses the exact quantized operands from this forward instance and quantizes
/// the actual incoming BF16 adjoints to E5M2 before either transposed dot.
pub fn append_backward(
    graph: &mut Graph,
    forward: &Forward,
    incoming: &[NodeId],
) -> Result<Backward, Error> {
    let (m, n, k) = forward.projection.dimensions();
    if incoming.len() != m * n || incoming.iter().any(|&id| id >= graph.nodes.len()) {
        return Err(Error::Graph("tiny FP8 linear backward shape"));
    }
    let quantized_incoming =
        append_quantize_batch(graph, incoming, forward.scales[1], Fp8Format::E5M2)?;
    let fusions = forward.projection.fusions();
    let dx = dot::append(
        graph,
        &quantized_incoming,
        &forward.quantized_weight,
        YnnProfile::for_fusion(fusions[1]).unwrap(),
    )?;
    let input_gradient = dequantize(graph, &dx, forward.scales[1], forward.scales[2]);
    let lhs = transpose(&quantized_incoming, m, n);
    let dw = dot::append(
        graph,
        &lhs,
        &forward.quantized_input,
        YnnProfile::for_fusion(fusions[2]).unwrap(),
    )?;
    let master_gradient = dequantize(graph, &dw, forward.scales[0], forward.scales[1]);
    Ok(Backward {
        quantized_incoming,
        input_gradient,
        master_gradient,
    })
}

#[cfg(test)]
mod carried_tests {
    use super::*;
    use crate::private_training::tiny_transformer_metadata_graph::{self as metadata, Mode};

    #[test]
    fn carried_dequantization_pairs_raw_fp32_scales_before_bf16_cast() {
        // Actual ordinary native step-two scale words: q input-VJP, k
        // master-VJP, and v forward. Rounding each scale before multiplying
        // changes these results by one BF16 unit (31b4, 322f, and 36f1).
        for (a, b, expected) in [
            (0x3621_2492, 0x3b0f_6db7, 0x31b5_0000),
            (0x3b94_9249, 0x3615_b6dc, 0x322e_0000),
            (0x3b94_9249, 0x3ace_db6d, 0x36f0_0000),
        ] {
            let mut graph = Graph::new(2);
            let one = graph.constant(1f32.to_bits());
            let output = dequantize(&mut graph, &[one], 0, 1);
            graph.outputs = output.clone();
            let values = graph.eval(&[a, b]).unwrap();
            assert_eq!(values[output[0]], expected);
        }
    }

    #[test]
    fn carried_history_scales_drive_all_quantizers_and_both_matrix_vjps() {
        let mut graph = Graph::new(metadata::STATE_WORDS);
        let state = (0..metadata::STATE_WORDS).collect::<Vec<_>>();
        let scales =
            metadata::append_carried_scales(&mut graph, &state, Mode::Active(Projection::Query))
                .unwrap();
        let (m, n, k) = Projection::Query.dimensions();
        let x = graph.constant(1.25f32.to_bits());
        let w = graph.constant(0.5f32.to_bits());
        let dy = graph.constant(0.0625f32.to_bits());
        let forward = append_forward_carried_second(
            &mut graph,
            Projection::Query,
            &vec![x; m * k],
            &vec![w; n * k],
            scales,
        )
        .unwrap();
        let backward = append_backward(&mut graph, &forward, &vec![dy; m * n]).unwrap();
        graph.outputs = forward
            .output
            .iter()
            .chain(&backward.input_gradient)
            .chain(&backward.master_gradient)
            .copied()
            .collect();
        let mut words = vec![0; metadata::STATE_WORDS];
        words[..3].fill(1f32.to_bits());
        for (offset, amax) in metadata::HISTORY_OFFSETS
            .into_iter()
            .zip([224f32, 14336f32, 56f32])
        {
            words[offset] = amax.to_bits();
        }
        let values = graph.eval(&words).unwrap();
        assert_eq!(
            scales.map(|id| values[id]),
            [0.5f32, 0.25f32, 0.125f32].map(f32::to_bits)
        );
        assert!(forward
            .quantized_input
            .iter()
            .all(|&id| values[id] == 2.5f32.to_bits()));
        assert!(forward
            .quantized_weight
            .iter()
            .all(|&id| values[id] == 4f32.to_bits()));
        assert!(backward
            .quantized_incoming
            .iter()
            .all(|&id| values[id] == 0.25f32.to_bits()));
        assert!(forward
            .output
            .iter()
            .all(|&id| values[id] == 5f32.to_bits()));
        assert!(backward
            .input_gradient
            .iter()
            .all(|&id| values[id] == 0.25f32.to_bits()));
        assert!(backward
            .master_gradient
            .iter()
            .all(|&id| values[id] == 0.3125f32.to_bits()));
    }
}
