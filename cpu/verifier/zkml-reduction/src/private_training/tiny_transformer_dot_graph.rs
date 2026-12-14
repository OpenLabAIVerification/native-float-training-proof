//! Ordered FP32/FTZ dots for the frozen CPU transformer's 33 YNN fusions.
//!
//! The original runtime's NEON microkernels initialize each output to +0 and
//! accumulate k in ascending order with one FMA per product. The observed
//! outer runtime schedules pack B then call one dot over the complete reduction
//! extent with null bias. Packing preserves scalar words. The internal cache
//! scheduler uses capacity 131072; the profiled F32 K product is at most 16,
//! nr <= 16 and kr is 1, 2 or 4. Its K-split threshold is at least 128, so no
//! profiled reduction splits. This is a bounded native-schedule derivation;
//! it does not assert a general XLA or hardware-refinement theorem.
//! Profiles below bind the public row-major shapes of those 33 HLO fusions.
//! Raw HLO `dot.78` has a separate, fixed-shape Eigen recipe below; it is
//! deliberately excluded from the YNN profile family.
//! BF16 conversion, when required, belongs to the surrounding native recipe.
//!
//! Runtime selector/schedule inspection and differential tests establish local
//! correspondence evidence, not a formal proof that a compiler refines HLO.
use super::fp32_graph::{Error, Graph, NodeId, Op};
use std::collections::HashMap;

/// A verifier-owned profile for one original `ynn_fusion[.index]` instruction.
/// Private fields prevent callers from manufacturing uninspected dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YnnProfile {
    fusion: usize,
    m: usize,
    n: usize,
    k: usize,
}

const SHAPES: [(usize, usize, usize); 33] = [
    (4, 8, 8),
    (4, 8, 8),
    (4, 8, 8),
    (8, 16, 4),
    (16, 8, 4),
    (16, 8, 4),
    (8, 8, 4),
    (8, 8, 4),
    (8, 4, 4),
    (8, 8, 4),
    (4, 8, 4),
    (8, 8, 4),
    (4, 8, 4),
    (4, 4, 8),
    (4, 8, 8),
    (4, 8, 16),
    (4, 16, 8),
    (4, 8, 16),
    (4, 16, 8),
    (4, 16, 8),
    (4, 8, 8),
    (4, 8, 4),
    (4, 8, 8),
    (4, 8, 8),
    (4, 8, 16),
    (4, 16, 8),
    (4, 16, 8),
    (4, 8, 8),
    (4, 8, 4),
    (4, 8, 8),
    (4, 4, 8),
    (4, 8, 8),
    (4, 8, 8),
];

impl YnnProfile {
    /// Index zero is the unnumbered `ynn_fusion`; indices 1..32 retain their
    /// exact native HLO suffix. Raw `dot.78` has no profile here.
    pub fn for_fusion(fusion: usize) -> Option<Self> {
        SHAPES
            .get(fusion)
            .map(|&(m, n, k)| Self { fusion, m, n, k })
    }
    pub fn fusion_index(self) -> usize {
        self.fusion
    }
    pub fn dimensions(self) -> (usize, usize, usize) {
        (self.m, self.n, self.k)
    }
}

fn flush(graph: &mut Graph, map: &mut HashMap<NodeId, NodeId>, id: NodeId) -> NodeId {
    if let Some(&flushed) = map.get(&id) {
        return flushed;
    }
    let flushed = graph.flush(id);
    map.insert(id, flushed);
    map.insert(flushed, flushed);
    flushed
}

/// Append the native per-coordinate FMA schedule for the indicated approved
/// fusion. LHS is row-major MxK and RHS is row-major KxN; output is row-major
/// MxN. Every input and result follows the pinned CPU's FTZ behavior.
pub fn append(
    graph: &mut Graph,
    lhs: &[NodeId],
    rhs: &[NodeId],
    profile: YnnProfile,
) -> Result<Vec<NodeId>, Error> {
    let (m, n, k) = profile.dimensions();
    if lhs.len() != m * k
        || rhs.len() != k * n
        || lhs.iter().chain(rhs).any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("native YNN dot input shape or node"));
    }
    let zero = graph.constant(0);
    let mut flushed = HashMap::new();
    let lhs: Vec<_> = lhs
        .iter()
        .map(|&id| flush(graph, &mut flushed, id))
        .collect();
    let rhs: Vec<_> = rhs
        .iter()
        .map(|&id| flush(graph, &mut flushed, id))
        .collect();
    let mut result = Vec::with_capacity(m * n);
    for row in 0..m {
        for column in 0..n {
            let mut acc = zero;
            for reduction in 0..k {
                acc = graph.operation_simplified(
                    Op::Fma,
                    lhs[row * k + reduction],
                    Some(rhs[reduction * n + column]),
                    Some(acc),
                );
                acc = flush(graph, &mut flushed, acc);
            }
            result.push(acc);
        }
    }
    Ok(result)
}

/// Append the separate raw HLO `dot.78`: BF16-expanded hidden activations and
/// unrounded FP32 loss cotangents are both row-major 4x8. The raw output is
/// row-major 8x8 in (hidden, vocabulary) order. Its later BF16 casts and
/// transpose belong to the head-gradient caller.
///
/// For the pinned arm64 runtime, both Eigen device branches select sequential
/// GEMM at M=N=8,K=4. The one-thread blocking heuristic preserves all four K
/// terms; the thread-pool cost model selects one thread and inner splitting
/// requires at least sixteen K terms per shard. The shared `gebp_kernel` takes
/// its eight-row/eight-column tail and applies four ascending-token FMLAs to
/// each accumulator, then `FMA(acc, 1, initialized_output_zero)`. This bounded
/// recipe is independent of the YNN selector and does not extend its profiles.
pub fn append_raw_head_gradient(
    graph: &mut Graph,
    hidden_bf16: &[NodeId],
    dlogits_fp32: &[NodeId],
) -> Result<Vec<NodeId>, Error> {
    if hidden_bf16.len() != 32
        || dlogits_fp32.len() != 32
        || hidden_bf16
            .iter()
            .chain(dlogits_fp32)
            .any(|&id| id >= graph.nodes.len())
    {
        return Err(Error::Graph("native raw head dot input shape or node"));
    }
    let zero = graph.constant(0);
    let one = graph.constant(0x3f80_0000);
    let mut flushed = HashMap::new();
    let hidden: Vec<_> = hidden_bf16
        .iter()
        .map(|&id| {
            let id = graph.bf16_cast(id);
            flush(graph, &mut flushed, id)
        })
        .collect();
    let dlogits: Vec<_> = dlogits_fp32
        .iter()
        .map(|&id| flush(graph, &mut flushed, id))
        .collect();
    let mut result = Vec::with_capacity(64);
    for hidden_column in 0..8 {
        for vocabulary_column in 0..8 {
            let mut acc = zero;
            for token in 0..4 {
                acc = graph.operation_simplified(
                    Op::Fma,
                    dlogits[token * 8 + vocabulary_column],
                    Some(hidden[token * 8 + hidden_column]),
                    Some(acc),
                );
                acc = flush(graph, &mut flushed, acc);
            }
            // The original Eigen GEMM writes into an output zeroed by memset.
            acc = graph.operation_simplified(Op::Fma, acc, Some(one), Some(zero));
            result.push(flush(graph, &mut flushed, acc));
        }
    }
    Ok(result)
}
