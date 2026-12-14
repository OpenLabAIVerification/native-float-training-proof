//! Native tiny-transformer shifted cross entropy and output-head arithmetic.
//!
//! The loss uses the frozen CPU exp/log approximations and the instruction
//! ordering of reduce_divide_fusion, not a mathematical softmax surrogate.
//! The public objective supervises positions 0,1,2 with weights [1,1,1,0].
//! Raw integer token words remain raw and determine shifted labels, including
//! the masked final label. No token is interpreted as a numerical FP32 value.
//! Graph construction/evaluation alone is not proof acceptance or a complete
//! refinement argument for the transformer.

use super::{
    fp32_graph::{Error, Graph, NodeId, Op},
    tiny_transformer_dot_graph::{self as dot, YnnProfile},
    tiny_transformer_native_math::{self as math, LogTail},
};
use std::collections::HashMap;

pub const SEQUENCE: usize = 4;
pub const VOCABULARY: usize = 8;
pub const WIDTH: usize = 8;
pub const ACTIVATION_WORDS: usize = SEQUENCE * WIDTH;
pub const MASTER_WORDS: usize = VOCABULARY * WIDTH;
pub const LOGIT_WORDS: usize = SEQUENCE * VOCABULARY;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outputs {
    pub activations_bf16: Vec<NodeId>,
    /// Canonical [vocabulary, hidden] master layout after native BF16 copying.
    pub head_bf16: Vec<NodeId>,
    pub logits: Vec<NodeId>,
    pub loss: NodeId,
    pub logits_grad: Vec<NodeId>,
    /// Native BF16-rounded head-input cotangent, expanded as FP32 words.
    pub hidden_grad: Vec<NodeId>,
    /// Canonical [vocabulary, hidden] raw FP32-expanded BF16 master gradient.
    pub head_grad: Vec<NodeId>,
    pub ce: LossOutputs,
}

impl Outputs {
    pub fn ordered(&self) -> Vec<NodeId> {
        self.activations_bf16
            .iter()
            .chain(&self.head_bf16)
            .copied()
            .chain(self.ce.ordered())
            .chain(self.hidden_grad.iter().copied())
            .chain(self.head_grad.iter().copied())
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LossOutputs {
    pub logits: Vec<NodeId>,
    pub labels: [NodeId; SEQUENCE],
    pub row_max: [NodeId; SEQUENCE],
    pub exponentials: Vec<NodeId>,
    pub denominators: [NodeId; SEQUENCE],
    pub target_logits: [NodeId; SEQUENCE],
    pub row_loss: [NodeId; SEQUENCE],
    pub loss: NodeId,
    /// Native FP32 CE cotangent before any head-gradient matrix multiply.
    pub logits_grad: Vec<NodeId>,
}

impl LossOutputs {
    pub fn ordered(&self) -> Vec<NodeId> {
        self.logits
            .iter()
            .copied()
            .chain(self.labels)
            .chain(self.row_max)
            .chain(self.exponentials.iter().copied())
            .chain(self.denominators)
            .chain(self.target_logits)
            .chain(self.row_loss)
            .chain([self.loss])
            .chain(self.logits_grad.iter().copied())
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
    fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Sub, a, Some(b), None)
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
    fn maximum(&mut self, a: NodeId, b: NodeId, zero: NodeId, negative_zero: NodeId) -> NodeId {
        let a = self.flush(a);
        let b = self.flush(b);
        let less = self.graph.less(a, b);
        let selected = self.graph.select(less, b, a);
        // Native FMAX's zero tie returns +0 when one operand is +0, and -0
        // when both are -0. Ordinary numeric comparison alone loses this tie.
        let a_negative_zero = self.graph.eq_bits(a, negative_zero);
        let b_positive_zero = self.graph.eq_bits(b, zero);
        let positive_zero_tie = self.graph.select(a_negative_zero, b_positive_zero, zero);
        self.graph.select(positive_zero_tie, zero, selected)
    }
}

/// Exact native loss/CE cotangent from already approved FP32 logits. This
/// independent boundary is useful while composing the native head dot region.
pub fn append_loss(
    graph: &mut Graph,
    logits: &[NodeId],
    tokens: &[NodeId; SEQUENCE],
) -> Result<LossOutputs, Error> {
    if logits.len() != LOGIT_WORDS
        || logits
            .iter()
            .chain(tokens)
            .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("tiny native head-loss input shape or node"));
    }
    let zero = graph.constant(0);
    let negative_zero = graph.constant(0x8000_0000);
    let one = graph.constant(0x3f80_0000);
    let negative_one = graph.constant(0xbf80_0000);
    let mask = [one, one, one, zero];
    let indices = std::array::from_fn::<_, VOCABULARY, _>(|i| graph.constant(i as u32));
    let labels = std::array::from_fn(|i| tokens[(i + 1) % SEQUENCE]);
    let mut n = Native {
        graph,
        flushed: HashMap::new(),
    };
    // The fixed mask is reduced by the native wrapped_reduce's ordinary
    // left-fold additions. Its nonzero total fixes the accepted branch.
    let mut supervised = zero;
    for &weight in &mask {
        supervised = n.add(supervised, weight);
    }
    let seed = n.div(one, supervised);
    let mut row_max = [zero; SEQUENCE];
    let mut denominators = [zero; SEQUENCE];
    let mut target_logits = [zero; SEQUENCE];
    let mut row_loss = [zero; SEQUENCE];
    let mut exponentials = Vec::with_capacity(LOGIT_WORDS);
    let mut logits_grad = Vec::with_capacity(LOGIT_WORDS);
    let mut weighted_sum = zero;
    for row in 0..SEQUENCE {
        let row_logits = &logits[row * VOCABULARY..(row + 1) * VOCABULARY];
        let mut maximum = n.flush(row_logits[0]);
        for &value in &row_logits[1..] {
            maximum = n.maximum(maximum, value, zero, negative_zero);
        }
        row_max[row] = maximum;
        let mut exps = [zero; VOCABULARY];
        let mut denominator = zero;
        for column in 0..VOCABULARY {
            let shifted = n.sub(row_logits[column], maximum);
            exps[column] = math::append_exp(n.graph, shifted)?;
            // Native wrapped_reduce.16 adds +0, exp0, exp1, ..., exp7.
            denominator = n.add(denominator, exps[column]);
        }
        denominators[row] = denominator;
        exponentials.extend(exps);
        let selected = indices.map(|id| n.graph.eq_bits(labels[row], id));
        let mut selection_count = zero;
        for &flag in &selected {
            selection_count = n
                .graph
                .operation_simplified(Op::Add, selection_count, Some(flag), None);
        }
        let checked = n.graph.assert_equal(selection_count, one);
        let mut target = zero;
        for column in 0..VOCABULARY {
            target = n.graph.select(selected[column], row_logits[column], target);
        }
        target = n.graph.select(checked, target, zero);
        target_logits[row] = target;
        let logarithm = math::append_log_positive(
            n.graph,
            denominator,
            if row == 0 {
                LogTail::Separate
            } else {
                LogTail::Fused
            },
        )?;
        let logsumexp = n.add(logarithm, maximum);
        let ce = n.sub(logsumexp, target);
        row_loss[row] = ce;
        // reduce_divide_fusion uses FMADD even for the first row into +0.
        weighted_sum = n.fma(ce, mask[row], weighted_sum);

        // Keep the actual division/multiplication schedule; (exp/denom)*seed
        // has a different rounding boundary from native (seed/denom)*exp.
        let scaled_seed = n.mul(seed, mask[row]);
        let row_scale = n.div(scaled_seed, denominator);
        let negative_seed = n.mul(negative_one, scaled_seed);
        for column in 0..VOCABULARY {
            let positive = n.mul(row_scale, exps[column]);
            let at_label = n.add(positive, negative_seed);
            let gradient = n.graph.select(selected[column], at_label, positive);
            logits_grad.push(n.graph.select(checked, gradient, zero));
        }
    }
    let loss = n.div(weighted_sum, supervised);
    Ok(LossOutputs {
        logits: logits.to_vec(),
        labels,
        row_max,
        exponentials,
        denominators,
        target_logits,
        row_loss,
        loss,
        logits_grad,
    })
}

/// Native unblocked V8 final head and CE, including the input cotangent.
/// Recorded YNN schedules 23/22 each make one full-K dot call with null bias;
/// the approved dot builder constrains ascending-K FMA/FTZ operations. The
/// head-master VJP uses the separately inspected raw HLO dot.78/Eigen builder,
/// followed by its own BF16 conversions and canonical transpose.
pub fn append(
    graph: &mut Graph,
    activations: &[NodeId],
    masters: &[NodeId],
    tokens: &[NodeId; SEQUENCE],
) -> Result<Outputs, Error> {
    if activations.len() != ACTIVATION_WORDS
        || masters.len() != MASTER_WORDS
        || activations
            .iter()
            .chain(masters)
            .chain(tokens)
            .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("native output-head input shape or node"));
    }
    let activations_bf16: Vec<_> = activations.iter().map(|&id| graph.bf16_cast(id)).collect();
    let head_bf16: Vec<_> = masters.iter().map(|&id| graph.bf16_cast(id)).collect();
    let transposed: Vec<_> = (0..WIDTH)
        .flat_map(|hidden| (0..VOCABULARY).map(move |vocabulary| (hidden, vocabulary)))
        .map(|(hidden, vocabulary)| head_bf16[vocabulary * WIDTH + hidden])
        .collect();
    let logits = dot::append(
        graph,
        &activations_bf16,
        &transposed,
        YnnProfile::for_fusion(23).ok_or(Error::Graph("native head dot profile"))?,
    )?;
    let ce = append_loss(graph, &logits, tokens)?;
    let hidden_raw = dot::append(
        graph,
        &ce.logits_grad,
        &head_bf16,
        YnnProfile::for_fusion(22).ok_or(Error::Graph("native head input-VJP dot profile"))?,
    )?;
    let hidden_grad = hidden_raw
        .into_iter()
        .map(|id| {
            let rounded = graph.bf16_cast(id); // fused_computation.293
            graph.bf16_cast(rounded) // single-replica all-reduce, wrapped_convert.34
        })
        .collect();
    let master_raw = dot::append_raw_head_gradient(graph, &activations_bf16, &ce.logits_grad)?;
    let master_rounded: Vec<_> = master_raw
        .into_iter()
        .map(|id| {
            let rounded = graph.bf16_cast(id); // fused_computation.143
            graph.bf16_cast(rounded) // single-replica all-reduce, wrapped_convert.41
        })
        .collect();
    let head_grad = (0..VOCABULARY)
        .flat_map(|vocabulary| (0..WIDTH).map(move |hidden| (vocabulary, hidden)))
        .map(|(vocabulary, hidden)| master_rounded[hidden * VOCABULARY + vocabulary])
        .collect();
    Ok(Outputs {
        activations_bf16,
        head_bf16,
        logits,
        loss: ce.loss,
        logits_grad: ce.logits_grad.clone(),
        hidden_grad,
        head_grad,
        ce,
    })
}
