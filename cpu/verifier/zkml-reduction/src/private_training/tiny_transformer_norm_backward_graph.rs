//! Instruction-derived native RMS input/gain VJPs for the tiny transformer.
//!
//! Reuse the approved normalization graph's saved FP32 inputs, variance,
//! inverse, BF16-normalized values and BF16 gain. The native derivative is an
//! explicit ordered binary32/FTZ computation, not a field-valued derivative
//! followed by one final conversion. Gain products AND each positional sum are
//! BF16-rounded. Input/post norms separately round their RMS cotangent before
//! adding the BF16 skip cotangent; the final norm has no skip addition.
//!
//! Sources: add_divide_fusion, multiply_reduce_fusion.6/.7/.9,
//! convert_reduce_fusion, reduce_convert_fusion, bitcast_copy_fusion,
//! add_convert_fusion.3/.6 in the frozen module. This builder authenticates no
//! external endpoints and does not independently approve a supplied graph.

use super::{
    fp32_graph::{Error, Graph, NodeId, Op},
    tiny_transformer_norm_graph as norm,
};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Input,
    PostAttention,
    Final,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outputs {
    pub dy_bf16: Vec<NodeId>,
    pub gained_dy_fp32: Vec<NodeId>,
    pub row_dot: [NodeId; norm::ROWS],
    pub inverse_variance: [NodeId; norm::ROWS],
    /// RMS-only BF16 cotangent before any residual skip addition.
    pub rms_dx: Vec<NodeId>,
    /// Final BF16 cotangent, expanded as raw FP32 words.
    pub dx: Vec<NodeId>,
    /// Raw FP32-expanded BF16 gain gradient, canonical feature order.
    pub dgain: Vec<NodeId>,
}

impl Outputs {
    pub fn ordered(&self) -> Vec<NodeId> {
        self.dy_bf16
            .iter()
            .chain(&self.gained_dy_fp32)
            .copied()
            .chain(self.row_dot)
            .chain(self.inverse_variance)
            .chain(
                self.rms_dx
                    .iter()
                    .chain(&self.dx)
                    .chain(&self.dgain)
                    .copied(),
            )
            .collect()
    }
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
    fn div(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Div, a, Some(b), None)
    }
    fn fma(&mut self, a: NodeId, b: NodeId, c: NodeId) -> NodeId {
        self.op(Op::Fma, a, Some(b), Some(c))
    }
}

/// Append the native RMS VJP using the same forward values. For Input and
/// PostAttention, `skip` is the 32-word cotangent of the residual branch and is
/// required. For Final, it must be absent. All supplied BF16 copies, including
/// dy/skip, retain raw signed zeros and subnormals until numerical arithmetic.
pub fn append(
    graph: &mut Graph,
    forward: &norm::Outputs,
    dy: &[NodeId],
    kind: Kind,
    skip: Option<&[NodeId]>,
) -> Result<Outputs, Error> {
    let skip_ok = match (kind, skip) {
        (Kind::Final, None) => true,
        (Kind::Input | Kind::PostAttention, Some(words)) => words.len() == norm::WORDS,
        _ => false,
    };
    if !skip_ok
        || dy.len() != norm::WORDS
        || forward.input_fp32.len() != norm::WORDS
        || forward.normalized_bf16.len() != norm::WORDS
        || forward.gain_bf16.len() != norm::WIDTH
        || forward
            .ordered()
            .iter()
            .chain(dy)
            .chain(skip.into_iter().flatten())
            .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph(
            "native RMS VJP input/forward/skip shape or node",
        ));
    }
    let zero = graph.constant(0);
    let half = graph.constant(0x3f00_0000);
    let quarter = graph.constant(0x3e80_0000);
    let negative_one = graph.constant(0xbf80_0000);
    let dy_bf16: Vec<_> = dy.iter().map(|&id| graph.bf16_cast(id)).collect();
    let skip_bf16: Option<Vec<_>> =
        skip.map(|words| words.iter().map(|&id| graph.bf16_cast(id)).collect());
    let mut n = Native {
        graph,
        flushed: HashMap::new(),
    };
    let mut gained = Vec::with_capacity(norm::WORDS);
    let mut row_dot = [zero; norm::ROWS];
    let mut inverse_variance = [zero; norm::ROWS];
    let mut rms_dx = Vec::with_capacity(norm::WORDS);
    let mut dx = Vec::with_capacity(norm::WORDS);
    for row in 0..norm::ROWS {
        let mut sum = zero;
        for feature in 0..norm::WIDTH {
            let i = row * norm::WIDTH + feature;
            let scaled = n.mul(forward.gain_bf16[feature], dy_bf16[i]);
            gained.push(scaled);
            // Every feature, including feature0 into +0, is one FMA.
            sum = n.fma(forward.input_fp32[i], scaled, sum);
        }
        row_dot[row] = sum;
        let ratio = n.div(forward.inverse_rms[row], forward.stabilized_variance[row]);
        inverse_variance[row] = ratio;
        // Actual kernels use positive .5 and FMLS. Keep all three separate
        // coefficient products instead of folding them into a .125 literal.
        let coefficient0 = n.mul(ratio, half);
        let coefficient1 = n.mul(sum, coefficient0);
        let coefficient = n.mul(coefficient1, quarter);
        // Exact sign flip expresses FMLS as a single-round FMA. It does not
        // round or flush an unrounded internal product, and preserves -0.
        let negative_coefficient = n.mul(negative_one, coefficient);
        for feature in 0..norm::WIDTH {
            let i = row * norm::WIDTH + feature;
            let direct = n.mul(forward.inverse_rms[row], gained[i]);
            let combined = n.fma(negative_coefficient, forward.input_fp32[i], direct);
            let rounded = n.graph.bf16_cast(combined);
            rms_dx.push(rounded);
            dx.push(match &skip_bf16 {
                None => rounded,
                Some(words) => {
                    let residual = n.add(words[i], rounded);
                    n.graph.bf16_cast(residual)
                }
            });
        }
    }
    let mut dgain = Vec::with_capacity(norm::WIDTH);
    for feature in 0..norm::WIDTH {
        let mut sum = zero;
        for row in 0..norm::ROWS {
            let i = row * norm::WIDTH + feature;
            let product = n.mul(dy_bf16[i], forward.normalized_bf16[i]);
            let rounded_product = n.graph.bf16_cast(product);
            let added = n.add(sum, rounded_product);
            // The reducer's JAX BF16 add is widened, added and BF16-rounded
            // after EACH position, including its first add to positive zero.
            sum = n.graph.bf16_cast(added);
        }
        dgain.push(if kind == Kind::Final {
            sum
        } else {
            n.graph.bf16_cast(sum)
        });
    }
    Ok(Outputs {
        dy_bf16,
        gained_dy_fp32: gained,
        row_dot,
        inverse_variance,
        rms_dx,
        dx,
        dgain,
    })
}
