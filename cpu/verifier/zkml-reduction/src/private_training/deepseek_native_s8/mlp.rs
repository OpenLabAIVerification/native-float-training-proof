//! Element-local SiLU/product and VJP for eight rows of sixteen features.
//! Position reductions and all linear projections remain separate components.
use crate::private_training::{
    fp32_graph::{Error, Graph, NodeId},
    tiny_transformer_mlp_graph as s4,
};
pub const WORDS: usize = 128;
#[derive(Clone, Debug)]
pub struct Forward {
    chunks: [s4::Forward; 2],
    pub sigmoid: Vec<NodeId>,
    pub silu: Vec<NodeId>,
    pub hidden: Vec<NodeId>,
}
#[derive(Clone, Debug)]
pub struct Backward {
    pub gate_gradient: Vec<NodeId>,
    pub up_gradient: Vec<NodeId>,
}
fn valid(graph: &Graph, a: &[NodeId], b: &[NodeId]) -> bool {
    a.len() == WORDS && b.len() == WORDS && a.iter().chain(b).all(|&n| n < graph.nodes.len())
}
pub fn append_forward(graph: &mut Graph, gate: &[NodeId], up: &[NodeId]) -> Result<Forward, Error> {
    if !valid(graph, gate, up) {
        return Err(Error::Graph("S8 MLP input shape or node"));
    }
    let chunks = [
        super::append_native(graph, |g| s4::append_forward(g, &gate[..64], &up[..64]))?,
        super::append_native(graph, |g| s4::append_forward(g, &gate[64..], &up[64..]))?,
    ];
    Ok(Forward {
        sigmoid: chunks
            .iter()
            .flat_map(|x| x.sigmoid.iter().copied())
            .collect(),
        silu: chunks.iter().flat_map(|x| x.silu.iter().copied()).collect(),
        hidden: chunks
            .iter()
            .flat_map(|x| x.hidden.iter().copied())
            .collect(),
        chunks,
    })
}
pub fn append_backward(
    graph: &mut Graph,
    f: &Forward,
    incoming: &[NodeId],
) -> Result<Backward, Error> {
    if incoming.len() != WORDS
        || incoming.iter().any(|&n| n >= graph.nodes.len())
        || f.hidden.len() != WORDS
    {
        return Err(Error::Graph("S8 MLP VJP shape or node"));
    }
    let b = [
        super::append_native(graph, |g| {
            s4::append_backward(g, &f.chunks[0], &incoming[..64])
        })?,
        super::append_native(graph, |g| {
            s4::append_backward(g, &f.chunks[1], &incoming[64..])
        })?,
    ];
    Ok(Backward {
        gate_gradient: b
            .iter()
            .flat_map(|x| x.gate_gradient.iter().copied())
            .collect(),
        up_gradient: b
            .iter()
            .flat_map(|x| x.up_gradient.iter().copied())
            .collect(),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_elements_retain_the_declared_derivative() {
        let mut g = Graph::new(384);
        let f = append_forward(
            &mut g,
            &(0..128).collect::<Vec<_>>(),
            &(128..256).collect::<Vec<_>>(),
        )
        .unwrap();
        let b = append_backward(&mut g, &f, &(256..384).collect::<Vec<_>>()).unwrap();
        g.outputs = f
            .hidden
            .iter()
            .chain(&b.gate_gradient)
            .chain(&b.up_gradient)
            .copied()
            .collect();
        let mut input = vec![0; 128];
        input.extend([2f32.to_bits(); 128]);
        input.extend([1f32.to_bits(); 128]);
        let v = g.eval(&input).unwrap();
        assert!(f.sigmoid.iter().all(|&n| v[n] == 0.5f32.to_bits()));
        assert!(f.hidden.iter().all(|&n| v[n] == 0));
        assert!(b.gate_gradient.iter().all(|&n| v[n] == 1f32.to_bits()));
        assert!(b.up_gradient.iter().all(|&n| v[n] == 0));
    }
}
