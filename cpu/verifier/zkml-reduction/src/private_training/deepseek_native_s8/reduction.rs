//! Fixed eight-term native reductions. The BF16 reducer rounds EVERY add,
//! including its initial +0 update. It is not a balanced FP32 reduction.
//! Current S8 HLO regions21/28/32 explicitly BF16-convert each reducer result.
use crate::private_training::fp32_graph::{Error, Graph, NodeId, Op};
/// Input row-major [8,8], result feature-major [8].
pub fn bf16_columns(graph: &mut Graph, words: &[NodeId]) -> Result<Vec<NodeId>, Error> {
    if words.len() != 64 || words.iter().any(|&n| n >= graph.nodes.len()) {
        return Err(Error::Graph("S8 BF16 column reduction shape or node"));
    }
    let zero = graph.constant(0);
    let mut out = Vec::with_capacity(8);
    for column in 0..8 {
        let mut acc = zero;
        for row in 0..8 {
            let a = graph.flush(acc);
            let b = graph.flush(words[row * 8 + column]);
            let sum = graph.native_operation_simplified(Op::Add, a, Some(b), None);
            let sum = graph.flush(sum);
            acc = graph.bf16_cast(sum);
        }
        out.push(acc);
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sequential_bf16_rounding_differs_from_one_final_round() {
        let mut g = Graph::new(64);
        let out = bf16_columns(&mut g, &(0..64).collect::<Vec<_>>()).unwrap();
        g.outputs = out.clone();
        let mut x = vec![0; 64];
        for r in 0..8 {
            x[r * 8] = if r == 0 {
                256f32.to_bits()
            } else {
                1f32.to_bits()
            };
        }
        let v = g.eval(&x).unwrap();
        assert_eq!(v[out[0]], 256f32.to_bits());
        assert_ne!(v[out[0]], 264f32.to_bits());
    }
}
