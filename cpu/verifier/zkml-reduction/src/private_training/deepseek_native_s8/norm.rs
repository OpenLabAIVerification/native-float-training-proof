//! Width-eight row-local native RMSNorm, reused twice for eight rows. The
//! explicit FP32 source is retained: a residual rounding point belongs to its
//! producer and is not invented here. S8 gain reduction is intentionally absent.
use crate::private_training::{
    fp32_graph::{Error, Graph, NodeId},
    tiny_transformer_norm_graph as s4,
};
pub const ROWS: usize = 8;
pub const WIDTH: usize = 8;
pub const WORDS: usize = 64;
#[derive(Clone, Debug)]
pub struct Forward {
    pub chunks: [s4::Outputs; 2],
    pub sum_squares: Vec<NodeId>,
    pub stabilized_variance: Vec<NodeId>,
    pub inverse_rms: Vec<NodeId>,
    pub normalized_bf16: Vec<NodeId>,
    pub output_bf16: Vec<NodeId>,
}
pub fn append_fp32(graph: &mut Graph, input: &[NodeId], gain: &[NodeId]) -> Result<Forward, Error> {
    if input.len() != WORDS
        || gain.len() != WIDTH
        || input.iter().chain(gain).any(|&n| n >= graph.nodes.len())
    {
        return Err(Error::Graph("S8 RMS input/gain shape or node"));
    }
    let chunks = [
        super::append_native(graph, |g| s4::append_fp32(g, &input[..32], gain))?,
        super::append_native(graph, |g| s4::append_fp32(g, &input[32..], gain))?,
    ];
    Ok(Forward {
        sum_squares: chunks.iter().flat_map(|x| x.sum_squares).collect(),
        stabilized_variance: chunks.iter().flat_map(|x| x.stabilized_variance).collect(),
        inverse_rms: chunks.iter().flat_map(|x| x.inverse_rms).collect(),
        normalized_bf16: chunks
            .iter()
            .flat_map(|x| x.normalized_bf16.iter().copied())
            .collect(),
        output_bf16: chunks
            .iter()
            .flat_map(|x| x.output_bf16.iter().copied())
            .collect(),
        chunks,
    })
}
/// One complete row relation. This stays within the coordinator's 32-anchor
/// admission: eight row inputs + eight gains + eight output words. It uses the
/// SAME row kernel as the S8 builder, without private-value specialization.
pub fn row_recipe() -> Result<(Graph, Vec<NodeId>), Error> {
    let mut graph = Graph::new(16);
    let row: Vec<_> = (0..8).collect();
    let gains: Vec<_> = (8..16).collect();
    // Four identical references instantiate the old fixed-row helper. Unused
    // rows are pruned by the ordinary graph compiler; row0 is the whole claim.
    let repeated: Vec<_> = (0..4).flat_map(|_| row.iter().copied()).collect();
    let output = super::append_native(&mut graph, |g| s4::append_fp32(g, &repeated, &gains))?;
    let result = output.output_bf16[..8].to_vec();
    graph.outputs = result.clone();
    let compact = graph.subgraph(&result)?;
    let outputs = compact.graph.outputs.clone();
    Ok((compact.graph, outputs))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rows_are_independent_and_have_identical_kernels() {
        let mut graph = Graph::new(72);
        let o = append_fp32(
            &mut graph,
            &(0..64).collect::<Vec<_>>(),
            &(64..72).collect::<Vec<_>>(),
        )
        .unwrap();
        graph.outputs = o.output_bf16.clone();
        let mut input: Vec<_> = (0..64)
            .map(|i| (((i as i32 % 13) - 6) as f32 * 0.125).to_bits())
            .collect();
        input.extend([1f32.to_bits(); 8]);
        let all = graph.eval(&input).unwrap();
        let (row_graph, row_nodes) = row_recipe().unwrap();
        for r in 0..8 {
            let mut local = input[r * 8..r * 8 + 8].to_vec();
            local.extend_from_slice(&input[64..]);
            let v = row_graph.eval(&local).unwrap();
            assert_eq!(
                o.output_bf16[r * 8..r * 8 + 8]
                    .iter()
                    .map(|&n| all[n])
                    .collect::<Vec<_>>(),
                row_nodes.iter().map(|&n| v[n]).collect::<Vec<_>>()
            );
        }
    }
    #[test]
    fn rejects_shape_before_graph_mutation() {
        let mut graph = Graph::new(72);
        let n = graph.nodes.len();
        assert!(append_fp32(
            &mut graph,
            &(0..63).collect::<Vec<_>>(),
            &(64..72).collect::<Vec<_>>()
        )
        .is_err());
        assert_eq!(graph.nodes.len(), n);
    }
}

pub use crate::private_training::tiny_transformer_norm_backward_graph::Kind;
#[derive(Clone, Debug)]
pub struct Backward {
    pub gained_dy_fp32: Vec<NodeId>,
    pub row_dot: Vec<NodeId>,
    pub inverse_variance: Vec<NodeId>,
    pub rms_dx: Vec<NodeId>,
    pub dx: Vec<NodeId>,
    pub dgain: Vec<NodeId>,
}
/// Same width-eight row VJP, followed by the independently declared eight-row
/// BF16 gain reduction. Never combine two already-rounded S4 gain sums.
pub fn append_backward(
    graph: &mut Graph,
    f: &Forward,
    dy: &[NodeId],
    kind: Kind,
    skip: Option<&[NodeId]>,
) -> Result<Backward, Error> {
    use crate::private_training::{
        fp32_graph::Op, tiny_transformer_norm_backward_graph as backward,
    };
    let ok = match (kind, skip) {
        (Kind::Final, None) => true,
        (Kind::Input | Kind::PostAttention, Some(s)) => s.len() == 64,
        _ => false,
    };
    if !ok
        || dy.len() != 64
        || dy
            .iter()
            .chain(skip.into_iter().flatten())
            .any(|&n| n >= graph.nodes.len())
    {
        return Err(Error::Graph("S8 RMS backward shape or node"));
    }
    let a = super::append_native(graph, |g| {
        backward::append(g, &f.chunks[0], &dy[..32], kind, skip.map(|s| &s[..32]))
    })?;
    let b = super::append_native(graph, |g| {
        backward::append(g, &f.chunks[1], &dy[32..], kind, skip.map(|s| &s[32..]))
    })?;
    let mut product = Vec::with_capacity(64);
    for i in 0..64 {
        let d = graph.bf16_cast(dy[i]);
        let d = graph.flush(d);
        let x = graph.flush(f.normalized_bf16[i]);
        let p = graph.native_operation_simplified(Op::Mul, d, Some(x), None);
        let p = graph.flush(p);
        product.push(graph.bf16_cast(p));
    }
    let dgain = super::reduction::bf16_columns(graph, &product)?;
    Ok(Backward {
        gained_dy_fp32: a
            .gained_dy_fp32
            .into_iter()
            .chain(b.gained_dy_fp32)
            .collect(),
        row_dot: a.row_dot.into_iter().chain(b.row_dot).collect(),
        inverse_variance: a
            .inverse_variance
            .into_iter()
            .chain(b.inverse_variance)
            .collect(),
        rms_dx: a.rms_dx.into_iter().chain(b.rms_dx).collect(),
        dx: a.dx.into_iter().chain(b.dx).collect(),
        dgain,
    })
}
