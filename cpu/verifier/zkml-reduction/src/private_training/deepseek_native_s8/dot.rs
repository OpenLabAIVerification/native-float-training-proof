//! Fixed native8x8x8 finite dot schedule for NON-Ozaki attention/head kernels.
//! This is a bounded schedule candidate with numeric correspondence evidence,
//! not a universal XLA/CPU refinement theorem. Output casts are explicit.
use crate::private_training::fp32_graph::{Error, Graph, NodeId, Op};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    Ynn,
    EigenOnePlusZero,
}
pub fn append(
    graph: &mut Graph,
    lhs: &[NodeId],
    rhs: &[NodeId],
    tail: Tail,
    bf16_output: bool,
) -> Result<Vec<NodeId>, Error> {
    if lhs.len() != 64 || rhs.len() != 64 || lhs.iter().chain(rhs).any(|&n| n >= graph.nodes.len())
    {
        return Err(Error::Graph("S8 nonprojection dot shape/node"));
    }
    let zero = graph.constant(0);
    let one = graph.constant(0x3f800000);
    let a: Vec<_> = lhs.iter().map(|&n| graph.flush(n)).collect();
    let b: Vec<_> = rhs.iter().map(|&n| graph.flush(n)).collect();
    let mut out = Vec::with_capacity(64);
    for row in 0..8 {
        for col in 0..8 {
            let mut acc = zero;
            for k in 0..8 {
                acc = graph.native_operation_simplified(
                    Op::Fma,
                    a[row * 8 + k],
                    Some(b[k * 8 + col]),
                    Some(acc),
                );
                acc = graph.flush(acc);
            }
            if tail == Tail::EigenOnePlusZero {
                acc = graph.native_operation_simplified(Op::Fma, acc, Some(one), Some(zero));
                acc = graph.flush(acc);
            }
            out.push(if bf16_output {
                graph.bf16_cast(acc)
            } else {
                acc
            });
        }
    }
    Ok(out)
}
pub fn transpose(words: &[NodeId]) -> Result<Vec<NodeId>, Error> {
    if words.len() != 64 {
        return Err(Error::Graph("S8 transpose shape"));
    }
    Ok((0..64).map(|i| words[(i % 8) * 8 + i / 8]).collect())
}
