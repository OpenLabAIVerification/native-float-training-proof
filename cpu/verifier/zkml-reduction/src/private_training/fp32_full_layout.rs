//! Canonical bounded packets for the complete provisional CPU FP32 backward.
//!
//! This is a compiler/layout, not a proof verifier. The enclosing verifier must
//! rebuild it from fp32_backward::Recipe, authenticate every local port against
//! one global indexed word table, and authenticate that table's source/output
//! boundaries. In particular, local packets alone do not prove their inputs
//! came from another packet or from the forward computation.
use super::{
    arithmetic,
    fp32_backward::Recipe,
    fp32_graph::{self, Graph, Node},
};
use crate::goldilocks::Goldilocks as B;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// Public recipe parameter, never selected from private values. Measurement
/// must establish that every resulting packet fits the unchanged backend caps.
pub const MAX_FP32_OPS_PER_PACKET: usize = 160;
pub const PARTS_PER_JOIN: usize = crate::adamw_native_private_pcs::MAX_ROOTS - 1;
/// Three projection joins plus one source join and one output join exhaust the
/// unchanged five-opening budget of the global word table.
pub const MAX_PARTS: usize =
    PARTS_PER_JOIN * (crate::adamw_native_private_pcs::MAX_NATIVE_OPENINGS - 2);
pub const MAX_TABLE_WORDS: usize = 16_384;
pub const MAX_LOCAL_PORT_WORDS: usize = 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub first_node: usize,
    pub end_node: usize,
    /// Ordered global GRAPH node IDs read as this local graph's input prefix.
    pub input_nodes: Vec<usize>,
    /// Every node in [first_node,end_node) is a local graph output, including
    /// constants and intermediate results not used by the final gradients.
    pub graph: Graph,
    /// Offset in the single concatenated local-port query column.
    pub query_offset: usize,
    /// Public GLOBAL TABLE IDs: graph node i occupies table index i+1.
    pub read_ids: Vec<usize>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub graph_sha256: [u8; 32],
    pub graph_nodes: usize,
    pub source_words: usize,
    pub parts: Vec<Part>,
    /// Concatenated local-port read schedule, zero-padded to a power of two.
    /// Table index0 is a separately authenticated canonical raw+0 word.
    pub reads: Vec<usize>,
    /// Canonical11 output tensor maps, in GLOBAL TABLE index order.
    pub gradient_reads: Vec<Vec<usize>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Graph,
    Shape,
    Part,
    Values,
    Resource,
}

fn finite(raw: u32) -> bool {
    raw & 0x7f80_0000 != 0x7f80_0000
}
fn operands(node: Node) -> Vec<usize> {
    node.dependencies()
}
fn local_part(global: &Graph, start: usize, end: usize, offset: usize) -> Result<Part, Error> {
    if start < global.input_len || start >= end || end > global.nodes.len() {
        return Err(Error::Shape);
    }
    let input_nodes = global.nodes[start..end]
        .iter()
        .flat_map(|&node| operands(node))
        .filter(|&node| node < start)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let mut graph = Graph::new(input_nodes.len());
    let mut mapped = vec![usize::MAX; end];
    for (local, &node) in input_nodes.iter().enumerate() {
        mapped[node] = local;
    }
    for node in start..end {
        mapped[node] = graph
            .append_node_remapped(global.nodes[node], &mapped)
            .map_err(|_| Error::Graph)?;
        graph.outputs.push(mapped[node]);
    }
    graph.validate().map_err(|_| Error::Graph)?;
    let read_ids = input_nodes
        .iter()
        .copied()
        .chain(start..end)
        .map(|node| node + 1)
        .collect();
    Ok(Part {
        first_node: start,
        end_node: end,
        input_nodes,
        graph,
        query_offset: offset,
        read_ids,
    })
}
/// The sole production partition rule. Graph/profile approval belongs to the
/// enclosing verifier; no layout supplied in a proof packet is authoritative.
pub fn plan(recipe: &Recipe) -> Result<Layout, Error> {
    let layout = plan_with_bound(recipe, MAX_FP32_OPS_PER_PACKET)?;
    if !layout.projection_supported() {
        return Err(Error::Resource);
    }
    Ok(layout)
}
fn plan_with_bound(recipe: &Recipe, max_ops: usize) -> Result<Layout, Error> {
    let global = &recipe.graph;
    global.validate().map_err(|_| Error::Graph)?;
    if max_ops == 0
        || global.input_len != 352
        || recipe.gradients.len() != 11
        || recipe.gradients.iter().map(|g| g.len).sum::<usize>() != 116
        || global.nodes.len() + 1 > 1usize << crate::adamw_wire_logup::MAX_VARIABLES
    {
        return Err(Error::Shape);
    }
    let mut parts = Vec::new();
    let mut reads = Vec::new();
    let mut start = global.input_len;
    let mut operations = 0;
    for node in global.input_len..global.nodes.len() {
        if global.nodes[node].is_gate() {
            if operations == max_ops {
                let part = local_part(global, start, node, reads.len())?;
                reads.extend_from_slice(&part.read_ids);
                parts.push(part);
                start = node;
                operations = 0;
            }
            operations += 1;
        }
    }
    if start < global.nodes.len() {
        let part = local_part(global, start, global.nodes.len(), reads.len())?;
        reads.extend_from_slice(&part.read_ids);
        parts.push(part);
    }
    if parts.is_empty() {
        return Err(Error::Shape);
    }
    let size = reads
        .len()
        .max(2)
        .checked_next_power_of_two()
        .ok_or(Error::Resource)?;
    if size > 1usize << crate::adamw_wire_logup::MAX_VARIABLES {
        return Err(Error::Resource);
    }
    reads.resize(size, 0);
    let gradient_reads = recipe
        .gradients
        .iter()
        .map(|g| g.nodes.iter().map(|&n| n + 1).collect())
        .collect();
    Ok(Layout {
        graph_sha256: global.digest().map_err(|_| Error::Graph)?,
        graph_nodes: global.nodes.len(),
        source_words: global.input_len,
        parts,
        reads,
        gradient_reads,
    })
}
impl Layout {
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"PRIVATE-CPU-FULL-FP32-BACKWARD-LAYOUT-v2\0");
        h.update(self.graph_sha256);
        for n in [
            MAX_FP32_OPS_PER_PACKET,
            self.graph_nodes,
            self.source_words,
            self.parts.len(),
            self.reads.len(),
        ] {
            h.update((n as u64).to_le_bytes());
        }
        for part in &self.parts {
            for n in [
                part.first_node,
                part.end_node,
                part.query_offset,
                part.input_nodes.len(),
            ] {
                h.update((n as u64).to_le_bytes());
            }
            for &n in &part.input_nodes {
                h.update((n as u64).to_le_bytes());
            }
        }
        for &n in &self.reads {
            h.update((n as u64).to_le_bytes());
        }
        for group in &self.gradient_reads {
            h.update((group.len() as u64).to_le_bytes());
            for &n in group {
                h.update((n as u64).to_le_bytes());
            }
        }
        h.finalize().into()
    }
    /// One table root and up to31 local port roots fit one projection join.
    pub fn single_join_supported(&self) -> bool {
        self.parts.len() <= PARTS_PER_JOIN
    }
    pub fn projection_batches(&self) -> usize {
        self.parts.len().div_ceil(PARTS_PER_JOIN)
    }
    /// This is only a shape/opening census. The enclosing verifier must still
    /// authenticate every projection, source/output map and helper root.
    pub fn projection_supported(&self) -> bool {
        !self.parts.is_empty()
            && self.parts.len() <= MAX_PARTS
            && self.graph_nodes + 1 <= MAX_TABLE_WORDS
            && self
                .parts
                .iter()
                .all(|p| p.read_ids.len() <= MAX_LOCAL_PORT_WORDS)
    }
}
fn words_ok(layout: &Layout, words: &[u32]) -> Result<(), Error> {
    if words.len() != layout.graph_nodes || words.iter().any(|&w| !finite(w)) {
        return Err(Error::Values);
    }
    Ok(())
}
pub fn table_values(layout: &Layout, words: &[u32]) -> Result<Vec<B>, Error> {
    words_ok(layout, words)?;
    Ok(std::iter::once(B::from(0u64))
        .chain(words.iter().map(|&w| B::from(w)))
        .collect())
}
pub fn port_values(layout: &Layout, index: usize, words: &[u32]) -> Result<Vec<B>, Error> {
    words_ok(layout, words)?;
    let part = layout.parts.get(index).ok_or(Error::Part)?;
    Ok(part
        .read_ids
        .iter()
        .map(|&id| B::from(words[id - 1]))
        .collect())
}
pub fn query_values(layout: &Layout, words: &[u32]) -> Result<Vec<B>, Error> {
    let table = table_values(layout, words)?;
    Ok(layout.reads.iter().map(|&id| table[id]).collect())
}
/// Compile an independent exact FP32 packet. Its port commitment must be joined
/// to the canonical global table by the enclosing global indexed argument.
pub fn compile_part(
    layout: &Layout,
    index: usize,
    words: &[u32],
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<usize>)>), Error> {
    words_ok(layout, words)?;
    let part = layout.parts.get(index).ok_or(Error::Part)?;
    let inputs = part
        .input_nodes
        .iter()
        .map(|&n| words[n])
        .collect::<Vec<_>>();
    let compiled = part.graph.compile(&inputs).map_err(|_| Error::Resource)?;
    let wires = compiled
        .input_words
        .iter()
        .chain(&compiled.output_words)
        .map(|w| w.raw)
        .collect::<Vec<_>>();
    if wires.len() != part.read_ids.len() {
        return Err(Error::Shape);
    }
    Ok((compiled.circuit, vec![("fp32-node-ports".into(), wires)]))
}

#[cfg(test)]
mod tests {
    use super::super::{
        attention_circuit as a, head_probability_circuit as hp, loss_circuit as loss,
        mlp_circuit as m, norm_circuit as n, step_circuit, token_binding_circuit::LabelRule,
    };
    use super::*;
    fn profile() -> step_circuit::Profile {
        step_circuit::Profile {
            attention: a::Profile {
                sequence: 4,
                features: 4,
                n1_frac: 10,
                rope_out_frac: 21,
                v_pre_frac: 12,
                requant_frac: 13,
                attn_frac: 20,
                head_domain: true,
                rope: crate::rope::RopeConfig::llama(2, 2, 0),
            },
            mlp: m::Profile {
                sequence: 4,
                width: 4,
                ff: 2,
                private_h_scales: true,
                gate_frac: 20,
                h_frac: 25,
                h_operand_frac: 0,
                h_block: 8,
                h_block_fracs: vec![],
                x2_frac: 10,
                out_frac: 4,
                out_shift: 0,
                x3_frac: 12,
            },
            norms: std::array::from_fn(|i| n::Profile {
                rows: 4,
                trainable_gains: true,
                params: crate::stark::norm::RmsNormParams {
                    n_col: 2,
                    in_frac: [4, 10, 10][i],
                    r_frac: [6, 6, 7][i],
                    eps_magnitude: 1,
                    accuracy_bits: 8,
                },
            }),
            probability: hp::Profile {
                sequence: 4,
                logical_vocab: 4,
                storage_vocab: 4,
                config: crate::wide_exp::WideExpConfig {
                    digit_bits: 8,
                    num_digits: 4,
                    frac_bits: 21,
                    out_frac_bits: 30,
                },
            },
            loss: loss::Profile {
                sequence: 4,
                vocab: 4,
                label_rule: LabelRule::ShiftedNextToken,
            },
        }
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Shape {
        wires: usize,
        linear: usize,
        mul: usize,
        bytes: usize,
    }
    impl Shape {
        fn of(c: &arithmetic::Circuit) -> Self {
            Self {
                wires: c.program.wires,
                linear: c.program.linear.len(),
                mul: c.program.mul.len(),
                bytes: c.program.byte_queries.len(),
            }
        }
        fn plus(self, rhs: Self) -> Self {
            Self {
                wires: self.wires + rhs.wires,
                linear: self.linear + rhs.linear,
                mul: self.mul + rhs.mul,
                bytes: self.bytes + rhs.bytes,
            }
        }
        fn minus(self, rhs: Self) -> Self {
            Self {
                wires: self.wires - rhs.wires,
                linear: self.linear - rhs.linear,
                mul: self.mul - rhs.mul,
                bytes: self.bytes - rhs.bytes,
            }
        }
        fn times(self, n: usize) -> Self {
            Self {
                wires: self.wires * n,
                linear: self.linear * n,
                mul: self.mul * n,
                bytes: self.bytes * n,
            }
        }
    }
    fn tag(op: fp32_graph::Op) -> usize {
        match op {
            fp32_graph::Op::Add => 0,
            fp32_graph::Op::Sub => 1,
            fp32_graph::Op::Mul => 2,
            fp32_graph::Op::Div => 3,
            fp32_graph::Op::Sqrt => 4,
            fp32_graph::Op::Fma => 5,
            fp32_graph::Op::NativeMul => 6,
            fp32_graph::Op::NativeDiv => 7,
            fp32_graph::Op::NativeFma => 8,
        }
    }
    fn costs() -> (Shape, Shape, Shape, [Shape; 9]) {
        let zero = Shape {
            wires: 2,
            linear: 1,
            mul: 0,
            bytes: 0,
        };
        let mut identity = Graph::new(1);
        identity.outputs = vec![0];
        let word = Shape::of(&identity.compile(&[0]).unwrap().circuit).minus(zero);
        let mut constant = Graph::new(0);
        let c = constant.constant(0);
        constant.outputs = vec![c];
        let constant = Shape::of(&constant.compile(&[]).unwrap().circuit).minus(zero);
        let ops = [
            fp32_graph::Op::Add,
            fp32_graph::Op::Sub,
            fp32_graph::Op::Mul,
            fp32_graph::Op::Div,
            fp32_graph::Op::Sqrt,
            fp32_graph::Op::Fma,
            fp32_graph::Op::NativeMul,
            fp32_graph::Op::NativeDiv,
            fp32_graph::Op::NativeFma,
        ];
        let mut op_costs = [Shape::default(); 9];
        for op in ops {
            let arity = match op {
                fp32_graph::Op::Sqrt => 1,
                fp32_graph::Op::Fma | fp32_graph::Op::NativeFma => 3,
                _ => 2,
            };
            let mut graph = Graph::new(arity);
            let y = graph.operation(op, 0, (arity > 1).then_some(1), (arity > 2).then_some(2));
            graph.outputs = vec![y];
            op_costs[tag(op)] =
                Shape::of(&graph.compile(&vec![1f32.to_bits(); arity]).unwrap().circuit)
                    .minus(zero.plus(word.times(arity)));
        }
        (zero, word, constant, op_costs)
    }
    fn estimate(g: &Graph, costs: &(Shape, Shape, Shape, [Shape; 9])) -> Shape {
        let (zero, word, constant, ops) = costs;
        g.nodes
            .iter()
            .skip(g.input_len)
            .fold(zero.plus(word.times(g.input_len)), |sum, node| {
                sum.plus(match node {
                    Node::Const { .. } => *constant,
                    Node::Operation { op, .. } => ops[tag(*op)],
                    Node::Input { .. } => panic!("invalid graph"),
                    _ => panic!("legacy cost model does not estimate selection gates"),
                })
            })
    }
    #[test]
    fn full_backward_public_costs_partition_and_all116_mapping() {
        let recipe = super::super::fp32_backward::build(&profile()).unwrap();
        let costs = costs();
        let full = estimate(&recipe.graph, &costs);
        let mut op_counts = [0usize; 9];
        for node in &recipe.graph.nodes {
            if let Node::Operation { op, .. } = node {
                op_counts[tag(*op)] += 1;
            }
        }
        eprintln!(
            "FULL_FP32_SHAPE nodes={} inputs={} outputs={} operations={:?} full_estimate={:?} op_costs={:?}",
            recipe.graph.nodes.len(),
            recipe.graph.input_len,
            recipe.graph.outputs.len(),
            op_counts,
            full,
            costs.3
        );
        for bound in [64, 96, 128, 160, 192, 256] {
            let l = plan_with_bound(&recipe, bound).unwrap();
            let shapes = l
                .parts
                .iter()
                .map(|p| estimate(&p.graph, &costs))
                .collect::<Vec<_>>();
            let max_linear = shapes.iter().map(|s| s.linear).max().unwrap();
            let max_wires = shapes.iter().map(|s| s.wires).max().unwrap();
            let max_chunks = shapes
                .iter()
                .map(|s| {
                    s.linear
                        .saturating_sub(1)
                        .max(s.mul)
                        .max(1)
                        .div_ceil((1 << crate::adamw_ssa_gkr::MAX_TRACE_VARIABLES) - 1)
                })
                .max()
                .unwrap();
            let program_limit = 1usize << crate::adamw_ssa::MAX_PROGRAM_VARIABLES;
            let backend_supported = max_chunks <= super::super::argument::MAX_CHUNKS
                && shapes.iter().all(|s| {
                    s.wires <= program_limit
                        && s.linear <= program_limit
                        && s.mul <= program_limit
                        && s.bytes <= program_limit
                });
            eprintln!(
                "FULL_FP32_PARTITION max_ops={} packets={} reads={} max_linear={} max_wires={} max_chunks={} projection_batches={} projection_supported={} backend_supported={} supported={}",
                bound,
                l.parts.len(),
                l.reads.len(),
                max_linear,
                max_wires,
                max_chunks,
                l.projection_batches(),
                l.projection_supported(),
                backend_supported,
                l.projection_supported() && backend_supported
            );
        }
        for gradient in &recipe.gradients {
            let sub = recipe.graph.subgraph(&gradient.nodes).unwrap();
            eprintln!(
                "FULL_FP32_ROLE name={} coordinates={} nodes={} shape={:?}",
                gradient.name,
                gradient.len,
                sub.graph.nodes.len(),
                estimate(&sub.graph, &costs)
            );
        }
        let l = plan(&recipe).unwrap();
        assert!(
            l.projection_supported(),
            "canonical intervals exceed the unchanged global table opening budget"
        );
        for part in &l.parts {
            let shape = estimate(&part.graph, &costs);
            let chunks = shape
                .linear
                .saturating_sub(1)
                .max(shape.mul)
                .max(1)
                .div_ceil((1 << crate::adamw_ssa_gkr::MAX_TRACE_VARIABLES) - 1);
            assert!(
                chunks <= super::super::argument::MAX_CHUNKS,
                "canonical{}-operation packet exceeds unchanged backend budget: {shape:?}",
                MAX_FP32_OPS_PER_PACKET
            );
        }
        assert_eq!(l.gradient_reads.iter().map(Vec::len).sum::<usize>(), 116);
        let mut node = recipe.graph.input_len;
        for p in &l.parts {
            assert_eq!(p.first_node, node);
            node = p.end_node;
            assert_eq!(
                p.read_ids.len(),
                p.input_nodes.len() + p.end_node - p.first_node
            );
        }
        assert_eq!(node, recipe.graph.nodes.len());
        for (actual, expected) in l.gradient_reads.iter().zip(&recipe.gradients) {
            assert_eq!(
                *actual,
                expected.nodes.iter().map(|n| n + 1).collect::<Vec<_>>()
            );
        }
        let words = recipe.graph.eval(&vec![0; recipe.graph.input_len]).unwrap();
        let query = query_values(&l, &words).unwrap();
        for (index, p) in l.parts.iter().enumerate() {
            let values = port_values(&l, index, &words).unwrap();
            assert_eq!(
                values,
                query[p.query_offset..p.query_offset + p.read_ids.len()]
            );
        }
        let (largest, expected) = l
            .parts
            .iter()
            .enumerate()
            .map(|(i, p)| (i, estimate(&p.graph, &costs)))
            .max_by_key(|(_, s)| s.linear.max(s.mul))
            .unwrap();
        eprintln!(
            "FULL_FP32_COMPILE largest_packet={} estimate={:?}",
            largest, expected
        );
        let (compiled, groups) = compile_part(&l, largest, &words).unwrap();
        let actual = Shape::of(&compiled);
        eprintln!(
            "FULL_FP32_COMPILE largest_packet={} actual={:?}",
            largest, actual
        );
        assert_eq!(
            actual, expected,
            "public additive operation-cost estimate drift"
        );
        compiled.check().unwrap();
        assert_eq!(groups.len(), 1);
        let values = groups[0]
            .1
            .iter()
            .map(|&w| compiled.witness[w])
            .collect::<Vec<_>>();
        assert_eq!(values, port_values(&l, largest, &words).unwrap());
        super::super::argument::program_chunks(&compiled.program)
            .expect("canonical local packet exceeds unchanged three-chunk budget");
    }
}
