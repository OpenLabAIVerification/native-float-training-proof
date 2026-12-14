//! S8 shifted cross entropy, separate from the native output-head dots.
//! Candidate S8 extension pending direct trace correspondence; the pinned
//! scalar native exp/log recipes and each rounding boundary are retained.
//!
//! The loss uses the frozen CPU exp/log approximations and the instruction
//! ordering of reduce_divide_fusion, not a mathematical softmax surrogate.
//! The public objective supervises positions0..6 with weights[1,1,1,1,1,1,1,0].
//! Raw integer token words remain raw and determine shifted labels, including
//! the masked final label. No token is interpreted as a numerical FP32 value.
//! Graph construction/evaluation alone is not proof acceptance or a complete
//! refinement argument for the transformer.

use crate::private_training::{
    fp32_graph::{Error, Graph, NodeId, Op},
    tiny_transformer_native_math::{self as math, LogTail},
};
use std::collections::HashMap;

pub const SEQUENCE: usize = 8;
pub const VOCABULARY: usize = 8;
pub const WIDTH: usize = 8;
pub const ACTIVATION_WORDS: usize = SEQUENCE * WIDTH;
pub const MASTER_WORDS: usize = VOCABULARY * WIDTH;
pub const LOGIT_WORDS: usize = SEQUENCE * VOCABULARY;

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
        let id = self.graph.native_operation_simplified(op, a, b, c);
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
    let mask = [one, one, one, one, one, one, one, zero];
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
            exps[column] = super::append_native(n.graph, |g| math::append_exp(g, shifted))?;
            // Native wrapped_reduce.16 adds +0, exp0, exp1, ..., exp7.
            denominator = n.add(denominator, exps[column]);
        }
        denominators[row] = denominator;
        exponentials.extend(exps);
        let selected = indices.map(|id| n.graph.eq_bits(labels[row], id));
        let mut selection_count = zero;
        for &flag in &selected {
            selection_count =
                n.graph
                    .native_operation_simplified(Op::Add, selection_count, Some(flag), None);
        }
        let checked = n.graph.assert_equal(selection_count, one);
        let mut target = zero;
        for column in 0..VOCABULARY {
            target = n.graph.select(selected[column], row_logits[column], target);
        }
        target = n.graph.select(checked, target, zero);
        target_logits[row] = target;
        let logarithm = super::append_native(n.graph, |g| {
            math::append_log_positive(
                g,
                denominator,
                if row == 0 {
                    LogTail::Separate
                } else {
                    LogTail::Fused
                },
            )
        })?;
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
            // The pinned compiled CPU contracts the target-coordinate update.
            // Its standalone positive value remains separately rounded for the
            // other coordinates. Reusing `positive` here loses an FMA boundary.
            let at_label = n.fma(row_scale, exps[column], negative_seed);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_fma_boundary_differs_from_separately_rounded_multiply_add() {
        // Public normal FP32 operands: (1+2^-23)*(1-2^-23)-1 = -2^-46.
        // The separately rounded product is1; an FMA retains the low product.
        let input = [0x3f80_0001, 0x3f7f_fffe, 0xbf80_0000];
        let mut graph = Graph::new(3);
        let (separate, fused) = {
            let mut n = Native {
                graph: &mut graph,
                flushed: HashMap::new(),
            };
            let product = n.mul(0, 1);
            (n.add(product, 2), n.fma(0, 1, 2))
        };
        graph.outputs = vec![separate, fused];
        let values = graph.eval(&input).unwrap();
        assert_eq!(values[separate], 0x0000_0000);
        assert_eq!(values[fused], 0xa880_0000);
        assert_ne!(values[separate], values[fused]);
    }

    #[test]
    fn s8_public_loss_logits_vjp_uses_target_fma_and_unfused_other_coordinates() {
        let mut graph = Graph::new(LOGIT_WORDS + SEQUENCE);
        let logits = (0..LOGIT_WORDS).collect::<Vec<_>>();
        let tokens = std::array::from_fn(|i| LOGIT_WORDS + i);
        let outputs = append_loss(&mut graph, &logits, &tokens).unwrap();
        graph.outputs = outputs.ordered();
        let mut input = vec![0u32; LOGIT_WORDS + SEQUENCE];
        let seed = 1.0f32 / 7.0f32;
        let mut distinguishable_targets = 0;
        // Fixed public dyadic matrices in[-.5,.5), unrelated to any training
        // fixture. The LCG merely enumerates reproducible numerical cases;
        // neither it nor these public words supply cryptographic randomness.
        let mut public_state = 0x5348_5231u32;
        for variant in 0..32 {
            for raw in &mut input[..LOGIT_WORDS] {
                public_state = public_state
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223);
                let numerator = (public_state >> 16) as i32 - 32_768;
                *raw = (numerator as f32 / 65_536.0).to_bits();
            }
            // Every raw token value appears as the target for every matrix.
            // The final row remains explicitly masked out in all cases.
            for target in 0..VOCABULARY {
                input[LOGIT_WORDS..].fill(target as u32);
                let values = graph.eval(&input).unwrap();
                for row in 0..SEQUENCE {
                    let denominator = f32::from_bits(values[outputs.denominators[row]]);
                    let scaled_seed = if row == SEQUENCE - 1 { 0.0 } else { seed };
                    let row_scale = scaled_seed / denominator;
                    for column in 0..VOCABULARY {
                        let i = row * VOCABULARY + column;
                        let exponential = f32::from_bits(values[outputs.exponentials[i]]);
                        let positive = row_scale * exponential;
                        let fused = row_scale.mul_add(exponential, -scaled_seed);
                        let expected = if column == target { fused } else { positive };
                        assert_eq!(
                            values[outputs.logits_grad[i]],
                            expected.to_bits(),
                            "public loss VJP variant={variant} target={target} row={row} column={column}"
                        );
                        if row < SEQUENCE - 1 && column == target {
                            distinguishable_targets +=
                                usize::from(fused.to_bits() != (positive - scaled_seed).to_bits());
                        }
                    }
                }
            }
        }
        assert!(
            distinguishable_targets > 0,
            "public loss cases must distinguish fused from separate target updates"
        );
    }
}
