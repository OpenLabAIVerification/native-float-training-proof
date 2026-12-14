//! S8 native causal probabilities and their BF16 autodiff VJP.
//! The old scalar schedule extends to EIGHT ordered terms. Current S8 HLO
//! regions26/30 distinguish FP32 forward sums from BF16 VJP reducer adds.
//! Numerical comparison against every approved trace boundary remains required.
//! Q/K/V projections, RoPE, QK/PV dots and their transposes are separate nodes.
//! In particular, the denominator sums FP32 exp values before its BF16 cast;
//! the numerator is separately BF16 rounded. The VJP follows those native
//! rounded operations, rather than substituting an ideal softmax derivative.
use crate::private_training::{
    fp32_graph::{Error, Graph, NodeId, Op},
    tiny_transformer_native_math::append_exp,
};

#[derive(Clone, Debug)]
pub struct Outputs {
    pub masked_scores: Vec<NodeId>,
    pub row_maximum: Vec<NodeId>,
    pub exponential: Vec<NodeId>,
    pub denominator: Vec<NodeId>,
    pub reciprocal: Vec<NodeId>,
    pub probability: Vec<NodeId>,
    pub score_gradient: Vec<NodeId>,
}

/// Retained native forward nodes. The backward builder reuses these exact
/// exponentials, denominator and reciprocal after the PV adjoint is available.
#[derive(Clone, Debug)]
pub struct Forward {
    pub masked_scores: Vec<NodeId>,
    pub row_maximum: Vec<NodeId>,
    pub exponential: Vec<NodeId>,
    pub denominator: Vec<NodeId>,
    pub reciprocal: Vec<NodeId>,
    pub probability: Vec<NodeId>,
    numerator_bf16: Vec<NodeId>,
    zero: NodeId,
    one: NodeId,
    negative_one: NodeId,
}

fn op(graph: &mut Graph, operation: Op, a: NodeId, b: NodeId) -> NodeId {
    let a = graph.flush(a);
    let b = graph.flush(b);
    let value = graph.native_operation_simplified(operation, a, Some(b), None);
    graph.flush(value)
}
fn bf16_op(graph: &mut Graph, operation: Op, a: NodeId, b: NodeId) -> NodeId {
    let value = op(graph, operation, a, b);
    graph.bf16_cast(value)
}
fn maximum(graph: &mut Graph, a: NodeId, b: NodeId, zero: NodeId, negative_zero: NodeId) -> NodeId {
    // Native FMAX obeys the pinned CPU's FZ mode even though the stored BF16
    // masked-score words preserve subnormals. Compare its flushed operands.
    let a = graph.flush(a);
    let b = graph.flush(b);
    let less = graph.less(a, b);
    let maximum = graph.select(less, b, a);
    // Native FMAX chooses +0 when both values compare equal zero but have
    // opposite signs. Comparisons alone would retain an input-dependent sign.
    let a_negative_zero = graph.eq_bits(a, negative_zero);
    let b_positive_zero = graph.eq_bits(b, zero);
    // Both EqBits outputs are exactly +0/+1. Selecting b or +0 is their
    // exact binary32 product, without an unnecessary general FP32 multiplier.
    let fix_zero = graph.select(a_negative_zero, b_positive_zero, zero);
    graph.select(fix_zero, zero, maximum)
}

/// Append native probabilities from16 FP32 QK dot outputs. No downstream
/// adjoint is needed to construct the probabilities consumed by the PV dot.
pub fn append_forward(graph: &mut Graph, scores: &[NodeId]) -> Result<Forward, Error> {
    if scores.len() != 64 || scores.iter().any(|&i| i >= graph.nodes.len()) {
        return Err(Error::Graph("tiny attention probability shape"));
    }
    let zero = graph.constant(0);
    let negative_zero = graph.constant(0x80000000);
    let one = graph.constant(1f32.to_bits());
    let negative_one = graph.constant((-1f32).to_bits());
    let mask = graph.constant((-998244352f32).to_bits());
    let mut output = Forward {
        masked_scores: Vec::with_capacity(64),
        row_maximum: Vec::with_capacity(8),
        exponential: Vec::with_capacity(64),
        denominator: Vec::with_capacity(8),
        reciprocal: Vec::with_capacity(8),
        probability: Vec::with_capacity(64),
        numerator_bf16: Vec::with_capacity(64),
        zero,
        one,
        negative_one,
    };
    for row in 0..8 {
        let mut masked = Vec::with_capacity(8);
        for column in 0..8 {
            let rounded = graph.bf16_cast(scores[row * 8 + column]);
            masked.push(if column <= row { rounded } else { mask });
        }
        let mut max = masked[0];
        for &score in &masked[1..] {
            max = maximum(graph, max, score, zero, negative_zero);
        }
        let mut exp32 = Vec::with_capacity(8);
        let mut exp16 = Vec::with_capacity(8);
        let mut denominator = zero;
        for &score in &masked {
            let difference = bf16_op(graph, Op::Sub, score, max);
            let exponential = super::append_native(graph, |g| append_exp(g, difference))?;
            exp32.push(exponential);
            exp16.push(graph.bf16_cast(exponential));
            denominator = op(graph, Op::Add, denominator, exponential);
        }
        let denominator = graph.bf16_cast(denominator);
        let reciprocal = op(graph, Op::Div, one, denominator);
        let mut probability = Vec::with_capacity(8);
        for &exponential in &exp16 {
            probability.push(bf16_op(graph, Op::Mul, exponential, reciprocal));
        }
        output.masked_scores.extend(masked);
        output.row_maximum.push(max);
        output.exponential.extend(exp32);
        output.denominator.push(denominator);
        output.reciprocal.push(reciprocal);
        output.probability.extend(probability);
        output.numerator_bf16.extend(exp16);
    }
    Ok(output)
}

/// Append the native BF16 probability VJP after the PV adjoint exists. It uses
/// the exact nodes retained by append_forward rather than recomputing a second
/// unrelated softmax or differentiating the exp approximation's instructions.
pub fn append_backward(
    graph: &mut Graph,
    forward: &Forward,
    incoming: &[NodeId],
) -> Result<Vec<NodeId>, Error> {
    if incoming.len() != 64
        || forward.masked_scores.len() != 64
        || forward.row_maximum.len() != 8
        || forward.exponential.len() != 64
        || forward.denominator.len() != 8
        || forward.reciprocal.len() != 8
        || forward.probability.len() != 64
        || forward.numerator_bf16.len() != 64
        || incoming
            .iter()
            .chain(&forward.masked_scores)
            .chain(&forward.row_maximum)
            .chain(&forward.exponential)
            .chain(&forward.denominator)
            .chain(&forward.reciprocal)
            .chain(&forward.probability)
            .chain(&forward.numerator_bf16)
            .chain([&forward.zero, &forward.one, &forward.negative_one])
            .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("tiny attention backward shape"));
    }
    let (zero, one, negative_one) = (forward.zero, forward.one, forward.negative_one);
    let mut score_gradient = Vec::with_capacity(64);
    for row in 0..8 {
        let denominator = forward.denominator[row];
        let reciprocal = forward.reciprocal[row];
        let exp16 = &forward.numerator_bf16[row * 8..row * 8 + 8];
        // Native autodiff of the division: the squared denominator is itself
        // BF16 rounded before the reciprocal and BF16 cast of that reciprocal.
        let squared = bf16_op(graph, Op::Mul, denominator, denominator);
        let inverse_square = bf16_op(graph, Op::Div, one, squared);
        let dy = (0..8)
            .map(|column| graph.bf16_cast(incoming[row * 8 + column]))
            .collect::<Vec<_>>();
        let mut denominator_gradient = zero;
        for column in 0..8 {
            let product = bf16_op(graph, Op::Mul, dy[column], inverse_square);
            let product = bf16_op(graph, Op::Mul, product, exp16[column]);
            // Unlike the forward exp32 denominator, region_98.145.clone
            // BF16-rounds EVERY reduction add (confirmed in native fusion234).
            denominator_gradient = bf16_op(graph, Op::Add, denominator_gradient, product);
        }
        let denominator_gradient = graph.bf16_cast(denominator_gradient);
        // Sign flip has no FTZ side effect, exactly as native FNEG.
        let denominator_gradient =
            graph.operation_simplified(Op::Mul, negative_one, Some(denominator_gradient), None);
        let denominator_gradient = graph.bf16_cast(denominator_gradient);
        for column in 0..8 {
            let direct = bf16_op(graph, Op::Mul, dy[column], reciprocal);
            let combined = bf16_op(graph, Op::Add, direct, denominator_gradient);
            let gradient = bf16_op(graph, Op::Mul, combined, exp16[column]);
            score_gradient.push(if column <= row { gradient } else { zero });
        }
    }
    Ok(score_gradient)
}

/// Combined compatibility wrapper for component fixtures with all inputs known.
pub fn append(graph: &mut Graph, scores: &[NodeId], incoming: &[NodeId]) -> Result<Outputs, Error> {
    if incoming.len() != 64 || incoming.iter().any(|&id| id >= graph.nodes.len()) {
        return Err(Error::Graph("tiny attention probability shape"));
    }
    let forward = append_forward(graph, scores)?;
    let score_gradient = append_backward(graph, &forward, incoming)?;
    Ok(Outputs {
        masked_scores: forward.masked_scores,
        row_maximum: forward.row_maximum,
        exponential: forward.exponential,
        denominator: forward.denominator,
        reciprocal: forward.reciprocal,
        probability: forward.probability,
        score_gradient,
    })
}

pub fn recipe() -> (Graph, Outputs) {
    let mut graph = Graph::new(128);
    let scores = (0..64).collect::<Vec<_>>();
    let incoming = (64..128).collect::<Vec<_>>();
    let outputs = append(&mut graph, &scores, &incoming).expect("fixed attention layout");
    graph.outputs = outputs
        .masked_scores
        .iter()
        .chain(&outputs.row_maximum)
        .chain(&outputs.exponential)
        .chain(&outputs.denominator)
        .chain(&outputs.reciprocal)
        .chain(&outputs.probability)
        .chain(&outputs.score_gradient)
        .copied()
        .collect();
    (graph, outputs)
}
