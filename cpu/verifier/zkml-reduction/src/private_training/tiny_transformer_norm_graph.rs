//! Exact native width-eight RMS normalization for the tiny CPU transformer.
//!
//! The three forward calls and the post-attention rematerialization share the
//! instruction order below. The post-attention forward call normalizes an
//! unrounded FP32 residual sum of two BF16 operands. Rounding that sum to BF16
//! before computing the norm would change the frozen native kernel.
//!
//! Native source objects are multiply_reduce_fusion.11/.10/.8,
//! add_rsqrt_fusion.3/.2, multiply_convert_fusion.42/.41/.34/.30/.29,
//! and convert_bitcast_fusion.51. Their original instructions, not only HLO
//! algebra, determine these FMA and BF16 rounding boundaries. Building or
//! evaluating the graph is not proof acceptance or endpoint authentication.

use super::fp32_graph::{Error, Graph, NodeId, Op};
use std::collections::HashMap;

pub const ROWS: usize = 4;
pub const WIDTH: usize = 8;
pub const WORDS: usize = ROWS * WIDTH;
pub const EPSILON_BITS: u32 = 0x3727_c5ac;
pub const ONE_EIGHTH_BITS: u32 = 0x3e00_0000;
const ONE_BITS: u32 = 0x3f80_0000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outputs {
    /// Actual FP32 values entering the squared reduction and normalization.
    /// These are BF16-expanded words for input/final norms, but an unrounded
    /// FP32 residual for the post-attention norm.
    pub input_fp32: Vec<NodeId>,
    pub gain_bf16: Vec<NodeId>,
    pub sum_squares: [NodeId; ROWS],
    pub stabilized_variance: [NodeId; ROWS],
    pub inverse_rms: [NodeId; ROWS],
    pub normalized_bf16: Vec<NodeId>,
    pub output_bf16: Vec<NodeId>,
}

impl Outputs {
    /// Explicit audit order, including internal witness nodes. These are not
    /// additional historical return values of the canonical training step.
    pub fn ordered(&self) -> Vec<NodeId> {
        self.input_fp32
            .iter()
            .chain(&self.gain_bf16)
            .copied()
            .chain(self.sum_squares)
            .chain(self.stabilized_variance)
            .chain(self.inverse_rms)
            .chain(self.normalized_bf16.iter().copied())
            .chain(self.output_bf16.iter().copied())
            .collect()
    }
}

fn validate(graph: &Graph, input: &[NodeId], gain: &[NodeId]) -> Result<(), Error> {
    if input.len() != WORDS
        || gain.len() != WIDTH
        || input.iter().chain(gain).any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("native RMS input/gain shape or node"));
    }
    Ok(())
}

struct Native<'a> {
    graph: &'a mut Graph,
    flushed: HashMap<NodeId, NodeId>,
}

impl Native<'_> {
    fn flush(&mut self, word: NodeId) -> NodeId {
        if let Some(&id) = self.flushed.get(&word) {
            return id;
        }
        let id = self.graph.flush(word);
        self.flushed.insert(word, id);
        self.flushed.insert(id, id);
        id
    }
    fn op(&mut self, op: Op, a: NodeId, b: Option<NodeId>, c: Option<NodeId>) -> NodeId {
        let a = self.flush(a);
        let b = b.map(|id| self.flush(id));
        let c = c.map(|id| self.flush(id));
        let id = self.graph.operation_simplified(op, a, b, c);
        self.flush(id)
    }
    fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Add, a, Some(b), None)
    }
    fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Mul, a, Some(b), None)
    }
    fn fma(&mut self, a: NodeId, b: NodeId, c: NodeId) -> NodeId {
        self.op(Op::Fma, a, Some(b), Some(c))
    }
    fn sqrt(&mut self, a: NodeId) -> NodeId {
        self.op(Op::Sqrt, a, None, None)
    }
    fn div(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Div, a, Some(b), None)
    }
}

fn append_core(graph: &mut Graph, input_fp32: Vec<NodeId>, gain: &[NodeId]) -> Outputs {
    let gain_bf16: Vec<_> = gain.iter().map(|&id| graph.bf16_cast(id)).collect();
    let eighth = graph.constant(ONE_EIGHTH_BITS);
    let epsilon = graph.constant(EPSILON_BITS);
    let one = graph.constant(ONE_BITS);
    let mut n = Native {
        graph,
        flushed: HashMap::new(),
    };
    let mut sums = [one; ROWS];
    let mut stabilized = [one; ROWS];
    let mut inverse = [one; ROWS];
    let mut normalized_bf16 = Vec::with_capacity(WORDS);
    let mut output_bf16 = Vec::with_capacity(WORDS);
    for row in 0..ROWS {
        let x = &input_fp32[row * WIDTH..(row + 1) * WIDTH];
        // Each SIMD lane is one complete row, not one partial row sum.
        // Native .11/.10 offsets 0x54/0x58 and FP32 .8 offsets 0x8c/0x90
        // round x1*x1 first, then contract x0*x0 with that rounded result.
        let mut sum = n.mul(x[1], x[1]);
        sum = n.fma(x[0], x[0], sum);
        for &value in &x[2..] {
            sum = n.fma(value, value, sum);
        }
        sums[row] = sum;
        // Native add_rsqrt_fusion.3 0x24..0x34 and .2 0x138 are FMADD.
        // The CPU then executes FSQRT followed by FDIV(1, root).
        stabilized[row] = n.fma(sum, eighth, epsilon);
        let root = n.sqrt(stabilized[row]);
        inverse[row] = n.div(one, root);
        for feature in 0..WIDTH {
            let scaled = n.mul(x[feature], inverse[row]);
            let normalized = n.graph.bf16_cast(scaled);
            let gained = n.mul(gain_bf16[feature], normalized);
            normalized_bf16.push(normalized);
            output_bf16.push(n.graph.bf16_cast(gained));
        }
    }
    Outputs {
        input_fp32,
        gain_bf16,
        sum_squares: sums,
        stabilized_variance: stabilized,
        inverse_rms: inverse,
        normalized_bf16,
        output_bf16,
    }
}

/// Input and final forward norms. Inputs are copied to BF16; passing an already
/// approved BF16 shadow is idempotent. Gains are the raw FP32 master words and
/// get their native BF16 copy before the separate gained-output multiply.
pub fn append(graph: &mut Graph, input: &[NodeId], gain: &[NodeId]) -> Result<Outputs, Error> {
    validate(graph, input, gain)?;
    let bf16 = input.iter().map(|&id| graph.bf16_cast(id)).collect();
    Ok(append_core(graph, bf16, gain))
}

/// Forward post-attention norm: copy both residual operands to BF16, add them
/// as FP32 with native FTZ, and retain that FP32 sum through the squared norm
/// and the inverse multiply. No BF16 residual rounding is inserted here.
pub fn append_residual(
    graph: &mut Graph,
    left: &[NodeId],
    right: &[NodeId],
    gain: &[NodeId],
) -> Result<Outputs, Error> {
    validate(graph, left, gain)?;
    validate(graph, right, gain)?;
    let left: Vec<_> = left.iter().map(|&id| graph.bf16_cast(id)).collect();
    let right: Vec<_> = right.iter().map(|&id| graph.bf16_cast(id)).collect();
    let mut n = Native {
        graph,
        flushed: HashMap::new(),
    };
    let residual = left
        .into_iter()
        .zip(right)
        .map(|(a, b)| n.add(a, b))
        .collect();
    Ok(append_core(n.graph, residual, gain))
}

/// The backward rematerialization's FP32 residual is already an approved
/// expression. This helper preserves its words and repeats the same native
/// RMS computation; it does not supply or constrain the normalization VJP.
pub fn append_fp32(graph: &mut Graph, input: &[NodeId], gain: &[NodeId]) -> Result<Outputs, Error> {
    validate(graph, input, gain)?;
    Ok(append_core(graph, input.to_vec(), gain))
}
