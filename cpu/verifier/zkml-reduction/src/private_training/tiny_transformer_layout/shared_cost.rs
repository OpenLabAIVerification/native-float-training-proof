//! Bounded public-control shared-decoder packet planning. Calibration appends
//! at most four operations to <=3 ordinary input words; no model packet is
//! compiled while choosing boundaries. Every cost is a structural upper bound,
//! never a measurement of the private fixture or a prover-supplied Program.
use super::*;
use crate::adamw_native_private_pcs as pcs;
use crate::adamw_ssa::{self, SharedDecodeCache};
use std::{collections::BTreeMap, sync::OnceLock};

/// Keep the witness below the observed expensive 2^21 -> 2^22 inverse-domain
/// transition. This is a packet policy, not an enlarged arithmetic/native cap.
pub const MAX_WITNESS_WORDS: usize = 1 << 21;
/// The first legacy packet is an exact matched-work pilot. Later regions each
/// contain at most four legacy packets, so changed boundaries can be compared
/// on a complete, identical numerical interval without running a whole step.
pub const LEGACY_PARTS_PER_REGION: usize = 4;
pub const COST_POLICY: &[u8] = b"shared-decode-cost-v2;actual-public-all-one-marginals;82-op-alias-cache-cases;native-before-round-ftz-tags6-through8;at-most3-prewarm-adds;memoized-once;raw-wire-identity;assert-equal-alias;external-inputs-distinct;compact-sqrt-no-cache;other-node-certified-v2;witness-at-most2097152;unchanged-kernel-native-port-caps;greedy-prefix-in-regions;anchor-old-end0-then-end4-end8;all-nodes-ports-pages-roles-preserved;no-private-control\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    op: u8,
    /// Canonical equality partition of the operands' *local raw wire* IDs.
    operands: [u8; 3],
    warm: u8,
}
fn arity(op: Op) -> usize {
    match op {
        Op::Sqrt => 1,
        Op::Fma | Op::NativeFma => 3,
        _ => 2,
    }
}
fn op_tag(op: Op) -> u8 {
    match op {
        Op::Add => 0,
        Op::Sub => 1,
        Op::Mul => 2,
        Op::Div => 3,
        Op::Sqrt => 4,
        Op::Fma => 5,
        Op::NativeMul => 6,
        Op::NativeDiv => 7,
        Op::NativeFma => 8,
    }
}
fn ssa_op(op: Op) -> adamw_ssa::Op {
    match op {
        Op::Add => adamw_ssa::Op::Add,
        Op::Sub => adamw_ssa::Op::Sub,
        Op::Mul => adamw_ssa::Op::Mul,
        Op::Div => adamw_ssa::Op::Div,
        Op::Sqrt => adamw_ssa::Op::Sqrt,
        Op::Fma => adamw_ssa::Op::Fma,
        Op::NativeMul => adamw_ssa::Op::NativeMul,
        Op::NativeDiv => adamw_ssa::Op::NativeDiv,
        Op::NativeFma => adamw_ssa::Op::NativeFma,
    }
}
fn difference(after: Shape, before: Shape) -> Result<Shape, Error> {
    Ok(Shape::new(
        after.wires.checked_sub(before.wires).ok_or(Error::Shape)?,
        after
            .linear
            .checked_sub(before.linear)
            .ok_or(Error::Shape)?,
        after.mul.checked_sub(before.mul).ok_or(Error::Shape)?,
        after.bytes.checked_sub(before.bytes).ok_or(Error::Shape)?,
    ))
}

/// There are82 cases: six per binary op, two for sqrt, and22 per FMA variant.
/// All scalar choices affect only the witness. The same append implementation
/// used by production lowering fixes the operation, alias and decode-cache
/// shape. Constants are reset to the same pinned zero/one wires on every
/// append. No virtual midpoint endpoint is prewarmed or shared.
fn calibrate() -> Result<BTreeMap<Key, Shape>, Error> {
    let mut table = BTreeMap::new();
    for op in [
        Op::Add,
        Op::Sub,
        Op::Mul,
        Op::Div,
        Op::Sqrt,
        Op::Fma,
        Op::NativeMul,
        Op::NativeDiv,
        Op::NativeFma,
    ] {
        let n = arity(op);
        for encoded in 0..3usize.pow(n as u32) {
            let mut code = encoded;
            let mut partition = [0u8; 3];
            for p in partition.iter_mut().take(n) {
                *p = (code % 3) as u8;
                code /= 3;
            }
            let mut unique = 0;
            let mut canonical = true;
            for &p in &partition[..n] {
                if p as usize > unique {
                    canonical = false;
                    break;
                }
                unique = unique.max(p as usize + 1);
            }
            if !canonical {
                continue;
            }
            for warm in 0..1u8 << unique {
                let mut graph = Graph::new(unique);
                graph.outputs = vec![0];
                let mut compiled = graph
                    .compile_with_lowering(
                        &vec![1f32.to_bits(); unique],
                        fp32_graph::Fp32Lowering::SharedDecodeV1,
                    )
                    .map_err(|_| Error::Program)?;
                let mut cache = SharedDecodeCache::default();
                for i in 0..unique {
                    if warm & (1 << i) != 0 {
                        let a = &compiled.input_words[i];
                        adamw_ssa::append_operation_with_shared_decodes(
                            &mut compiled.circuit,
                            &mut cache,
                            adamw_ssa::Op::Add,
                            a,
                            Some(a),
                            None,
                            2f32.to_bits(),
                        )
                        .map_err(|_| Error::Program)?;
                    }
                }
                let before = Shape::of(&compiled.circuit.program);
                let operand = |i: usize| &compiled.input_words[partition[i] as usize];
                let result = match op {
                    Op::Add | Op::Fma | Op::NativeFma => 2f32.to_bits(),
                    Op::Sub => 0,
                    _ => 1f32.to_bits(),
                };
                adamw_ssa::append_operation_with_shared_decodes(
                    &mut compiled.circuit,
                    &mut cache,
                    ssa_op(op),
                    operand(0),
                    (n >= 2).then(|| operand(1)),
                    (n == 3).then(|| operand(2)),
                    result,
                )
                .map_err(|_| Error::Program)?;
                let cost = difference(Shape::of(&compiled.circuit.program), before)?;
                table.insert(
                    Key {
                        op: op_tag(op),
                        operands: partition,
                        warm,
                    },
                    cost,
                );
            }
        }
    }
    if table.len() != 82 {
        return Err(Error::Shape);
    }
    Ok(table)
}
static COSTS: OnceLock<Result<BTreeMap<Key, Shape>, Error>> = OnceLock::new();
fn costs() -> Result<&'static BTreeMap<Key, Shape>, Error> {
    COSTS.get_or_init(calibrate).as_ref().map_err(|e| *e)
}

struct Tracker<'a> {
    start: usize,
    identities: &'a mut [usize],
    decoded: BTreeSet<usize>,
}
impl Tracker<'_> {
    fn identity(&self, node: usize) -> usize {
        if node < self.start {
            node
        } else {
            self.identities[node]
        }
    }
    fn cost(&self, node: Node) -> Result<Shape, Error> {
        let Node::Operation { op, a, b, c } = node else {
            return Ok(node_cost(node));
        };
        let mut identities = Vec::new();
        let mut operands = [0u8; 3];
        let mut warm = 0;
        for (i, node) in std::iter::once(a).chain(b).chain(c).enumerate() {
            let id = self.identity(node);
            let position = match identities.iter().position(|&x| x == id) {
                Some(i) => i,
                None => {
                    identities.push(id);
                    identities.len() - 1
                }
            };
            operands[i] = position as u8;
            if self.decoded.contains(&id) {
                warm |= 1 << position;
            }
        }
        costs()?
            .get(&Key {
                op: op_tag(op),
                operands,
                warm,
            })
            .copied()
            .ok_or(Error::Shape)
    }
    fn accept(&mut self, id: usize, node: Node) {
        self.identities[id] = match node {
            Node::AssertEqual { a, .. } => self.identity(a),
            _ => id,
        };
        if let Node::Operation { op, a, b, c } = node {
            // ByteLookupGkr's compact sqrt returns before Builder::decode.
            if op != Op::Sqrt {
                for input in std::iter::once(a).chain(b).chain(c) {
                    self.decoded.insert(self.identity(input));
                }
                self.decoded.insert(id);
            }
        }
    }
}

/// Half-open historical part intervals defining exact matched numerical spans.
/// These anchors are fixed by policy before any shared costs are observed.
pub fn legacy_regions(parts: usize) -> Vec<std::ops::Range<usize>> {
    let mut result = Vec::new();
    let mut start = 0;
    while start < parts {
        let end = if start == 0 {
            1
        } else {
            (start + LEGACY_PARTS_PER_REGION).min(parts)
        };
        result.push(start..end);
        start = end;
    }
    result
}
pub(super) fn plan_parts(global: &Graph, legacy: &[Part]) -> Result<Vec<Part>, Error> {
    costs()?;
    let mut parts = Vec::new();
    let mut identities = (0..global.nodes.len()).collect::<Vec<_>>();
    for region in legacy_regions(legacy.len()) {
        let end = legacy[region.end - 1].end_node;
        let mut start = legacy[region.start].first_node;
        while start < end {
            let mut tracker = Tracker {
                start,
                identities: &mut identities,
                decoded: BTreeSet::new(),
            };
            let mut inputs = BTreeSet::new();
            let mut operations = BASE_COST;
            let mut node = start;
            while node < end {
                let additional = global.nodes[node]
                    .dependencies()
                    .into_iter()
                    .filter(|&id| id < start && !inputs.contains(&id))
                    .collect::<BTreeSet<_>>();
                let candidate_operations = operations.plus(tracker.cost(global.nodes[node])?);
                let input_count = inputs.len() + additional.len();
                let candidate = candidate_operations.plus(INPUT_COST.times(input_count));
                let ports = input_count + node + 1 - start;
                if !candidate.supported()
                    || candidate.wires > MAX_WITNESS_WORDS
                    || ports > MAX_PORT_WORDS
                {
                    break;
                }
                inputs.extend(additional);
                operations = candidate_operations;
                tracker.accept(node, global.nodes[node]);
                node += 1;
            }
            if node == start {
                return Err(Error::Resource);
            }
            let estimate = operations.plus(INPUT_COST.times(inputs.len()));
            parts.push(local_part(global, start, node, estimate)?);
            start = node;
        }
    }
    Ok(parts)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InverseGeometry {
    pub witness_words: usize,
    pub native_witness_words: usize,
    pub kernel_operand_words: Vec<usize>,
    pub port_read_words: usize,
    pub byte_query_words: usize,
    /// Sum of the logical query/table domains of every indexed relation,
    /// plus the byte query domain and fixed 256-entry byte table if present.
    /// This is a public scan-work count, never a time or proof-size estimate.
    pub relation_entries: usize,
    pub witness_native_openings: usize,
    pub port_native_openings: usize,
}
fn padded(n: usize) -> usize {
    n.max(2).next_power_of_two()
}
/// Conservative geometry of one <=PAGE_WORDS raw port and its byte column.
/// This is the same power-of-two layout as step_layout::plan: every source
/// block is >=2^15, so all native column alignments divide each block.
pub fn inverse_geometry(shape: Shape, ports: usize) -> Result<InverseGeometry, Error> {
    if !shape.supported()
        || shape.wires < 2
        || ports == 0
        || ports > MAX_PORT_WORDS
        || ports > shape.wires
    {
        return Err(Error::Shape);
    }
    let witness_words = padded(shape.wires);
    let minimum = 1 << pcs::MIN_VARIABLES;
    let mut kernel_operand_words = Vec::new();
    for i in 0..shape.kernel_chunks() {
        let linear = 1 + shape
            .linear
            .saturating_sub(1)
            .saturating_sub(i * KERNEL_BODY_ROWS)
            .min(KERNEL_BODY_ROWS);
        let mul = shape
            .mul
            .saturating_sub(i * KERNEL_BODY_ROWS)
            .min(KERNEL_BODY_ROWS);
        kernel_operand_words.push(8 * padded(linear.max(mul)));
    }
    let byte_query_words = if shape.bytes == 0 {
        0
    } else {
        padded(shape.bytes)
    };
    let port_read_words = if shape.bytes == 0 {
        minimum
    } else {
        (minimum + byte_query_words.max(minimum)).next_power_of_two()
    };
    let witness_native_openings = kernel_operand_words.len() + 2;
    // Indexed wire join once, plus one opening for each distinct boundary
    // source geometry (raw port and optional larger byte column).
    let port_native_openings = 2 + usize::from(shape.bytes > minimum);
    if witness_native_openings > pcs::MAX_NATIVE_OPENINGS
        || port_native_openings > pcs::MAX_NATIVE_OPENINGS
    {
        return Err(Error::Resource);
    }
    let relation_entries = kernel_operand_words.iter().sum::<usize>()
        + (kernel_operand_words.len() + 1) * witness_words
        + port_read_words
        + byte_query_words
        + if shape.bytes == 0 { 0 } else { 256 };
    Ok(InverseGeometry {
        witness_words,
        native_witness_words: witness_words.max(minimum),
        kernel_operand_words,
        port_read_words,
        byte_query_words,
        relation_entries,
        witness_native_openings,
        port_native_openings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_enumerates_all_shared_alias_and_cache_cases() {
        let table = costs().unwrap();
        assert_eq!(table.len(), 82);
        for op in [
            Op::Add,
            Op::Sub,
            Op::Mul,
            Op::Div,
            Op::Sqrt,
            Op::Fma,
            Op::NativeMul,
            Op::NativeDiv,
            Op::NativeFma,
        ] {
            let n = arity(op);
            let mut partition = [0; 3];
            for (i, p) in partition.iter_mut().take(n).enumerate() {
                *p = i as u8;
            }
            let cold = table[&Key {
                op: op_tag(op),
                operands: partition,
                warm: 0,
            }];
            let hot = table[&Key {
                op: op_tag(op),
                operands: partition,
                warm: (1 << n) - 1,
            }];
            assert!(cold.bounds(hot));
            if op == Op::Sqrt {
                assert_eq!(cold, hot);
            } else {
                assert!(cold.wires > hot.wires);
            }
        }
    }

    pub(super) fn estimate(graph: &Graph) -> Shape {
        let mut identities = (0..graph.nodes.len()).collect::<Vec<_>>();
        let mut tracker = Tracker {
            start: graph.input_len,
            identities: &mut identities,
            decoded: BTreeSet::new(),
        };
        let mut shape = BASE_COST.plus(INPUT_COST.times(graph.input_len));
        for (id, &node) in graph.nodes.iter().enumerate().skip(graph.input_len) {
            shape = shape.plus(tracker.cost(node).unwrap());
            tracker.accept(id, node);
        }
        shape
    }

    #[test]
    fn public_marginals_bound_aliases_values_and_compact_sqrt() {
        let mut g = Graph::new(3);
        let add = g.operation(Op::Add, 0, Some(1), None);
        let alias = g.nodes.len();
        g.nodes.push(Node::AssertEqual { a: add, b: add });
        let mul = g.operation(Op::Mul, alias, Some(alias), None);
        let div = g.operation(Op::Div, mul, Some(2), None);
        let sqrt = g.operation(Op::Sqrt, div, None, None);
        let fma = g.operation(Op::Fma, sqrt, Some(0), Some(alias));
        g.outputs = vec![fma];
        let bound = estimate(&g);
        for input in [
            [1f32.to_bits(); 3],
            [0, 0x8000_0000, 1f32.to_bits()],
            [0x0080_0000, 0x0080_0000, 1f32.to_bits()],
        ] {
            let compiled = g
                .compile_with_lowering(&input, fp32_graph::Fp32Lowering::SharedDecodeV1)
                .unwrap();
            assert!(bound.bounds(Shape::of(&compiled.circuit.program)));
            compiled.circuit.check().unwrap();
        }
    }

    #[test]
    fn inverse_geometry_matches_public_port_layout_at_padding_transitions() {
        for bytes in [0, 1, 32_768, 32_769, 262_144, 262_145] {
            let shape = Shape::new(1_000_000, 800_000, 400_000, bytes);
            let geometry = inverse_geometry(shape, 7_902).unwrap();
            let mut groups = vec![("ports".to_owned(), vec![0; 7_902])];
            if bytes != 0 {
                groups.push(("bytes".to_owned(), vec![0; bytes]));
            }
            let ports = super::super::super::step_layout::plan(shape.wires, &groups).unwrap();
            assert_eq!(geometry.port_read_words, ports.final_wires);
            assert_eq!(
                geometry.port_native_openings,
                super::super::super::step_layout::port_openings(&ports).unwrap()
            );
            assert!(geometry.witness_native_openings <= 5);
        }
        let old =
            inverse_geometry(Shape::new(2_185_977, 1_520_431, 660_219, 236_312), 7_902).unwrap();
        let shared =
            inverse_geometry(Shape::new(1_981_919, 1_354_271, 629_661, 202_187), 7_902).unwrap();
        assert_eq!(old.witness_words, 4_194_304);
        assert_eq!(shared.witness_words, 2_097_152);
        assert_eq!(old.relation_entries - shared.relation_entries, 8_388_608);
        assert!(inverse_geometry(Shape::new(MAX_LOCAL_WIRES + 1, 1, 0, 0), 1).is_err());
        assert!(inverse_geometry(Shape::new(100, 1, 0, 0), MAX_PORT_WORDS + 1).is_err());
    }

    #[test]
    fn canonical_fresh_carried_coverage_and_default_identity() {
        for step in [
            tiny::ExecutionStep::Fresh,
            tiny::ExecutionStep::CarriedSecond,
        ] {
            let recipe = model::recipe_for(step).unwrap();
            let old = plan(&recipe).unwrap();
            let explicit = plan_with_planner(
                &recipe,
                PacketPlanner::ConservativeV1,
                fp32_graph::Fp32Lowering::SharedDecodeV1,
            )
            .unwrap();
            assert_eq!(old, explicit);
            let new = plan_with_planner(
                &recipe,
                PacketPlanner::SharedDecodeCostV1,
                fp32_graph::Fp32Lowering::SharedDecodeV1,
            )
            .unwrap();
            assert_ne!(old.digest(), new.digest());
            assert_eq!(old.graph_sha256, new.graph_sha256);
            assert_eq!(old.sources, new.sources);
            assert_eq!(old.outputs, new.outputs);
            assert_eq!(old.page_count, new.page_count);
            let mut end = new.source_words;
            for part in &new.parts {
                assert_eq!(part.first_node, end);
                assert!(part.end_node > part.first_node);
                end = part.end_node;
                assert!(part.estimated.supported());
                assert!(part.estimated.wires <= MAX_WITNESS_WORDS);
                assert!(part.port_nodes.len() <= MAX_PORT_WORDS);
                let expected = local_part(
                    &recipe.graph,
                    part.first_node,
                    part.end_node,
                    part.estimated,
                )
                .unwrap();
                assert_eq!(*part, expected);
                let geometry = inverse_geometry(part.estimated, part.port_nodes.len()).unwrap();
                assert!(geometry.witness_native_openings <= pcs::MAX_NATIVE_OPENINGS);
                assert!(
                    super::super::super::tiny_transformer_package::frame_limits::argument_limit(
                        part.estimated,
                        &[part.port_nodes.len()],
                        super::super::super::tiny_transformer_package::codec::ProofCodec::Legacy
                    )
                    .is_ok()
                );
            }
            assert_eq!(end, new.graph_nodes);
            assert_eq!(new.parts[0].first_node, old.parts[0].first_node);
            assert_eq!(new.parts[0].end_node, old.parts[0].end_node);
            for region in legacy_regions(old.parts.len()) {
                assert!(
                    new.parts
                        .iter()
                        .any(|p| p.end_node == old.parts[region.end - 1].end_node)
                );
            }
            assert!(
                plan_with_planner(
                    &recipe,
                    PacketPlanner::SharedDecodeCostV1,
                    fp32_graph::Fp32Lowering::IndependentV1
                )
                .is_err()
            );
            assert!(approved_part(&new, 0).is_err());
            let mut modified = new;
            modified.planner = PacketPlanner::ConservativeV1;
            assert_eq!(modified.validate(), Err(Error::Modified));
        }
    }
}

#[cfg(test)]
mod native_ftz_cost_tests {
    use super::*;
    #[test]
    fn native_ftz_calibration_costs_bound_actual_edge_and_normal_graphs() {
        for (op, edge, normal) in [
            (
                Op::NativeMul,
                vec![0x3f7fffff, 0x00800000],
                vec![0x3f800000, 0x00800000],
            ),
            (
                Op::NativeDiv,
                vec![0x00ffffff, 0x40000000],
                vec![0x01000000, 0x40000000],
            ),
            (
                Op::NativeFma,
                vec![0x3f7fffff, 0x00800000, 0],
                vec![0x3f800000, 0x00800000, 0],
            ),
        ] {
            let n = arity(op);
            let mut graph = Graph::new(n);
            let out = graph.operation(op, 0, Some(1), (n == 3).then_some(2));
            graph.outputs = vec![out];
            let estimate = tests::estimate(&graph);
            for input in [edge, normal] {
                let compiled = graph
                    .compile_with_lowering(&input, fp32_graph::Fp32Lowering::SharedDecodeV1)
                    .unwrap();
                compiled.circuit.check().unwrap();
                assert!(estimate.bounds(Shape::of(&compiled.circuit.program)));
            }
        }
    }
}
