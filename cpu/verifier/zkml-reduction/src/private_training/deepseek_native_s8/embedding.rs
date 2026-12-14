//! Pinned tiny-model input gather: hidden i32 IDs -> selected FP32 master row
//! -> native BF16 compute copy. Token words are raw integer encodings, never
//! interpreted as numerical FP32 values or flushed as arithmetic operands.
//!
//! The approved vocabulary is eight and the sequence length is eight. This
//! deliberately small correctness graph does not claim a scalable selector.
use crate::private_training::fp32_graph::{Error, Graph, NativeUnary, NodeId, Op};

pub const SEQUENCE: usize = 8;
pub const VOCABULARY: usize = 8;
pub const WIDTH: usize = 8;

#[derive(Clone, Debug)]
pub struct Outputs {
    /// Row-major [position, hidden], expanded BF16 words.
    pub activations: Vec<NodeId>,
    /// Rolled labels, including the masked final position.
    pub labels: Vec<NodeId>,
}

/// Native embedding scatter adds positions in sequence order, rounding to
/// BF16 after each matching update and widening the result for FP32 storage.
pub fn append_backward(
    graph: &mut Graph,
    tokens: &[NodeId; SEQUENCE],
    incoming: &[NodeId; SEQUENCE * WIDTH],
) -> Result<Vec<NodeId>, Error> {
    if tokens
        .iter()
        .chain(incoming)
        .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("embedding backward input node"));
    }
    let zero = graph.constant(0);
    let indices = std::array::from_fn::<_, VOCABULARY, _>(|i| graph.constant(i as u32));
    let mut flags = Vec::with_capacity(SEQUENCE);
    for &token in tokens {
        let checked = graph.native_unary(NativeUnary::TokenId3Bits, token);
        flags.push(indices.map(|index| graph.eq_bits(checked, index)));
    }
    let mut gradient = Vec::with_capacity(VOCABULARY * WIDTH);
    for row in 0..VOCABULARY {
        for column in 0..WIDTH {
            let mut acc = zero;
            for position in 0..SEQUENCE {
                let selected = flags[position][row];
                let delta = graph.select(selected, incoming[position * WIDTH + column], zero);
                let a = graph.flush(delta);
                let b = graph.flush(acc);
                let sum = graph.native_operation_simplified(Op::Add, a, Some(b), None);
                let sum = graph.flush(sum);
                let sum = graph.bf16_cast(sum);
                // Skip nonmatching updates bit-for-bit, including zero signs.
                acc = graph.select(selected, sum, acc);
            }
            gradient.push(acc);
        }
    }
    Ok(gradient)
}

/// Inputs are the eight raw token words followed by the 64 FP32 embedding
/// masters. No seed, fixture ID or particular row contents enter this graph.
pub fn recipe() -> (Graph, Outputs) {
    let mut graph = Graph::new(SEQUENCE + VOCABULARY * WIDTH);
    let tokens = std::array::from_fn(|i| i);
    let masters = std::array::from_fn(|i| SEQUENCE + i);
    let outputs = append(&mut graph, &tokens, &masters).expect("fixed embedding layout");
    graph.outputs = outputs
        .activations
        .iter()
        .chain(&outputs.labels)
        .copied()
        .collect();
    (graph, outputs)
}

pub fn append(
    graph: &mut Graph,
    tokens: &[NodeId; SEQUENCE],
    masters: &[NodeId; VOCABULARY * WIDTH],
) -> Result<Outputs, Error> {
    if tokens
        .iter()
        .chain(masters)
        .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("embedding input node"));
    }
    let zero = graph.constant(0);
    // These constants are raw i32 IDs, not the encodings of 1.0, 2.0, etc.
    let indices = std::array::from_fn::<_, VOCABULARY, _>(|i| graph.constant(i as u32));
    let mut activations = Vec::with_capacity(SEQUENCE * WIDTH);
    let mut checked_tokens = Vec::with_capacity(SEQUENCE);
    for &token in tokens {
        let checked = graph.native_unary(NativeUnary::TokenId3Bits, token);
        checked_tokens.push(checked);
        let selected = indices.map(|index| graph.eq_bits(checked, index));
        for column in 0..WIDTH {
            let mut value = zero;
            for row in 0..VOCABULARY {
                value = graph.select(selected[row], masters[row * WIDTH + column], value);
            }
            // Every selector depends on the checked raw ID, retaining the
            // compact range constraints in each extracted output's ancestry.
            activations.push(graph.bf16_cast(value));
        }
    }
    let labels = (0..SEQUENCE)
        .map(|i| checked_tokens[(i + 1) % SEQUENCE])
        .collect();
    Ok(Outputs {
        activations,
        labels,
    })
}
