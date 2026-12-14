//! Canonical bounded packets and paged raw-word addresses for the complete
//! tiny transformer. This is a compiler, not a proof acceptance entry point.
//! Every local port must be authenticated against its mapped global page;
//! source/output role maps and page padding require their own authenticated
//! joins. A packet alone establishes no provenance for its input words.
use super::{
    fp32_graph::{self, Fp8Format, Graph, NativeUnary, Node, Op},
    tiny_transformer::{self as tiny, Role},
    tiny_transformer_model_graph as model,
};
use crate::{adamw_ssa::Program, goldilocks::Goldilocks as B};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// Public, versioned packet policy; never selected from private tensor words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PacketPlanner {
    #[default]
    ConservativeV1,
    SharedDecodeCostV1,
}
impl PacketPlanner {
    pub fn label(self) -> &'static str {
        match self {
            Self::ConservativeV1 => "conservative-node-cost-v1",
            Self::SharedDecodeCostV1 => "shared-decode-cost-v1",
        }
    }
    pub fn validate_lowering(self, lowering: fp32_graph::Fp32Lowering) -> Result<(), Error> {
        if self == Self::SharedDecodeCostV1 && lowering != fp32_graph::Fp32Lowering::SharedDecodeV1
        {
            return Err(Error::Planner);
        }
        Ok(())
    }
}

pub mod shared_cost;

pub const PAGE_WORDS: usize = 16_384;
pub const MAX_PORT_WORDS: usize = PAGE_WORDS;
/// Derived from the checked canonical202124-node manifest under COST_POLICY.
/// These are this new profile's bounds; no backend/global cap is enlarged.
pub const MAX_PARTS: usize = 207;
pub const MAX_PAGES: usize = 13;
/// Separate bounded allowance for full carried history reductions. Fresh v1
/// keeps its original limits/digest; these do not enlarge any backend cap.
pub const CARRIED_MAX_PARTS: usize = 215;
pub const CARRIED_MAX_PAGES: usize = 19;
fn part_limit(step: tiny::ExecutionStep) -> usize {
    match step {
        tiny::ExecutionStep::Fresh => MAX_PARTS,
        tiny::ExecutionStep::CarriedSecond => CARRIED_MAX_PARTS,
    }
}
fn page_limit(step: tiny::ExecutionStep) -> usize {
    match step {
        tiny::ExecutionStep::Fresh => MAX_PAGES,
        tiny::ExecutionStep::CarriedSecond => CARRIED_MAX_PAGES,
    }
}
pub const MAX_LOCAL_WIRES: usize = 1 << crate::adamw_ssa::MAX_PROGRAM_VARIABLES;
pub const MAX_KERNEL_CHUNKS: usize = super::argument::MAX_CHUNKS;
pub const KERNEL_BODY_ROWS: usize = (1 << crate::adamw_ssa_gkr::MAX_TRACE_VARIABLES) - 1;
const COST_POLICY: &[u8] = b"tiny792-node-cost-v2;fixed-byte-gkr-gadgets;op-wire-alias-slack128;assert-equal-order-max1wire2linear;other-roundup16;all-node-outputs;immediate-external-inputs;greedy-prefix;page16384;no-sentinel\0";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub wires: usize,
    pub linear: usize,
    pub mul: usize,
    pub bytes: usize,
}
impl Shape {
    const fn new(wires: usize, linear: usize, mul: usize, bytes: usize) -> Self {
        Self {
            wires,
            linear,
            mul,
            bytes,
        }
    }
    pub fn of(program: &Program) -> Self {
        Self::new(
            program.wires,
            program.linear.len(),
            program.mul.len(),
            program.byte_queries.len(),
        )
    }
    pub fn plus(self, rhs: Self) -> Self {
        Self::new(
            self.wires + rhs.wires,
            self.linear + rhs.linear,
            self.mul + rhs.mul,
            self.bytes + rhs.bytes,
        )
    }
    pub fn times(self, n: usize) -> Self {
        Self::new(
            self.wires * n,
            self.linear * n,
            self.mul * n,
            self.bytes * n,
        )
    }
    pub fn bounds(self, actual: Self) -> bool {
        actual.wires <= self.wires
            && actual.linear <= self.linear
            && actual.mul <= self.mul
            && actual.bytes <= self.bytes
    }
    pub fn kernel_chunks(self) -> usize {
        self.linear
            .saturating_sub(1)
            .max(self.mul)
            .max(1)
            .div_ceil(KERNEL_BODY_ROWS)
    }
    pub fn supported(self) -> bool {
        self.wires <= MAX_LOCAL_WIRES
            && self.linear <= MAX_LOCAL_WIRES
            && self.mul <= MAX_LOCAL_WIRES
            && self.bytes <= MAX_LOCAL_WIRES
            && self.kernel_chunks() <= MAX_KERNEL_CHUNKS
    }
}
pub const BASE_COST: Shape = Shape::new(2, 1, 0, 0);
pub const INPUT_COST: Shape = Shape::new(71, 33, 39, 0);

/// Public additive upper bounds, calibrated on each fixed gadget variant.
/// Arithmetic gadgets have fixed sizes independent of finite private values.
/// The additional128 wires on Op nodes also covers append_operation's
/// temporary check before its child operand wires are aliased into the parent.
pub fn node_cost(node: Node) -> Shape {
    let measured = match node {
        Node::Input { .. } => return INPUT_COST,
        Node::Const { .. } => Shape::new(72, 35, 39, 0),
        Node::Operation { op, .. } => {
            let cost = match op {
                Op::Add => Shape::new(10296, 8155, 1486, 1701),
                Op::Sub => Shape::new(10297, 8156, 1486, 1701),
                Op::Mul => Shape::new(11833, 9168, 1791, 2097),
                Op::Div => Shape::new(12559, 9442, 2223, 2101),
                Op::Sqrt => Shape::new(1081, 877, 303, 0),
                Op::Fma => Shape::new(15453, 11995, 2385, 2666),
                // Fixed exact additive sizes of the before-round FZ gadgets,
                // calibrated on public edge/normal controls. The common128
                // wire alias slack below remains unchanged. Shared decoding
                // uses its separate82-case calibrated table.
                Op::NativeMul => Shape::new(12386, 9609, 1865, 2174),
                Op::NativeDiv => Shape::new(13214, 9963, 2278, 2243),
                Op::NativeFma => Shape::new(16020, 12447, 2461, 2745),
            };
            return cost.plus(Shape::new(128, 0, 0, 0));
        }
        Node::Less { .. } => Shape::new(222, 140, 89, 0),
        Node::EqBits { .. } => Shape::new(76, 37, 42, 0),
        Node::Select { .. } => Shape::new(74, 36, 41, 0),
        // assert_zero sorts raw wires before reducing its prefix. With two
        // distinct raw wires the remaining coefficient is either +1 (wire
        // alias) or -1 (one new wire and gate). The final assertion adds one
        // more gate. Coincident raw wires compact away and cost less.
        Node::AssertEqual { .. } => return Shape::new(1, 2, 0, 0),
        Node::Bf16Cast { .. } => Shape::new(109, 68, 44, 0),
        Node::Pow2Half { ceil: false, .. } => Shape::new(174, 90, 90, 0),
        Node::Pow2Half { ceil: true, .. } => Shape::new(175, 91, 90, 0),
        Node::Flush { .. } => Shape::new(89, 45, 77, 0),
        Node::NativeUnary {
            op: NativeUnary::FloorSmall,
            ..
        } => Shape::new(11434, 8846, 1974, 1701),
        Node::NativeUnary {
            op: NativeUnary::MantissaHalf,
            ..
        } => Shape::new(94, 57, 39, 0),
        Node::NativeUnary {
            op: NativeUnary::ExponentAsFloat,
            ..
        } => Shape::new(3388, 1566, 1824, 0),
        Node::NativeUnary {
            op: NativeUnary::Negate,
            ..
        } => Shape::new(96, 64, 48, 0),
        Node::NativeUnary {
            op: NativeUnary::TokenId3Bits,
            ..
        } => Shape::new(72, 64, 39, 0),
        Node::Fp8Cast {
            format: Fp8Format::E4M3Fn,
            ..
        } => Shape::new(773, 611, 191, 8),
        Node::Fp8Cast {
            format: Fp8Format::E5M2,
            ..
        } => Shape::new(758, 599, 188, 8),
    };
    let up = |n: usize| n.div_ceil(16) * 16;
    Shape::new(
        up(measured.wires),
        up(measured.linear),
        up(measured.mul),
        up(measured.bytes),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordRef {
    pub page: usize,
    pub offset: usize,
}
impl WordRef {
    pub fn for_node(node: usize) -> Self {
        Self {
            page: node / PAGE_WORDS,
            offset: node % PAGE_WORDS,
        }
    }
    pub fn node(self) -> usize {
        self.page * PAGE_WORDS + self.offset
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoleMap {
    pub role: Role,
    pub words: Vec<WordRef>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub first_node: usize,
    pub end_node: usize,
    pub input_nodes: Vec<usize>,
    pub graph: Graph,
    /// Raw input wires followed by raw outputs for ALL nodes in the interval.
    pub port_nodes: Vec<usize>,
    pub estimated: Shape,
}
impl Part {
    pub fn port_map(&self) -> Vec<WordRef> {
        self.port_nodes
            .iter()
            .map(|&n| WordRef::for_node(n))
            .collect()
    }
    pub fn pages(&self) -> Vec<usize> {
        self.port_nodes
            .iter()
            .map(|n| n / PAGE_WORDS)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub planner: PacketPlanner,
    pub step: tiny::ExecutionStep,
    pub graph_sha256: [u8; 32],
    pub graph_nodes: usize,
    pub source_words: usize,
    pub page_count: usize,
    pub parts: Vec<Part>,
    pub sources: Vec<RoleMap>,
    pub outputs: Vec<RoleMap>,
    canonical_digest: [u8; 32],
    control_values: Vec<u32>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Graph,
    Shape,
    Part,
    Values,
    Resource,
    Program,
    Modified,
    Planner,
}

pub fn zero_control_inputs(recipe: &model::Recipe) -> Vec<u32> {
    let mut words = vec![0; model::INPUT_WORDS];
    words[..4].copy_from_slice(&[0, 1, 2, 3]);
    for &id in &recipe.inputs.masters[640..664] {
        words[id] = 1f32.to_bits();
    }
    for state in &recipe.inputs.fp8 {
        for &id in &state[..3] {
            words[id] = 1f32.to_bits();
        }
    }
    if recipe.step == tiny::ExecutionStep::CarriedSecond {
        for &id in &recipe.inputs.counters {
            words[id] = 1;
        }
        for &id in &recipe.inputs.fp8[7] {
            words[id] = 0;
        }
    }
    words[recipe.inputs.learning_rate] =
        super::tiny_transformer_optimizer_graph::LEARNING_RATE_BITS;
    words
}
pub fn zero_control_values(recipe: &model::Recipe) -> Result<Vec<u32>, Error> {
    recipe
        .graph
        .eval(&zero_control_inputs(recipe))
        .map_err(|_| Error::Values)
}

fn local_part(global: &Graph, start: usize, end: usize, estimated: Shape) -> Result<Part, Error> {
    let input_nodes = global.nodes[start..end]
        .iter()
        .flat_map(Node::dependencies)
        .filter(|&id| id < start)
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
    let port_nodes = input_nodes.iter().copied().chain(start..end).collect();
    Ok(Part {
        first_node: start,
        end_node: end,
        input_nodes,
        graph,
        port_nodes,
        estimated,
    })
}

/// Reconstruct and compare the verifier-owned model before planning. Private
/// inputs and actual fixture values never select packet boundaries or graphs.
pub fn plan(recipe: &model::Recipe) -> Result<Layout, Error> {
    plan_with_planner(
        recipe,
        PacketPlanner::ConservativeV1,
        fp32_graph::Fp32Lowering::IndependentV1,
    )
}

/// Replanning requires an explicit public shared-decoder compiler selection.
/// The default path retains every historical boundary and digest byte.
pub fn plan_with_planner(
    recipe: &model::Recipe,
    planner: PacketPlanner,
    lowering: fp32_graph::Fp32Lowering,
) -> Result<Layout, Error> {
    planner.validate_lowering(lowering)?;
    let canonical = model::recipe_for(recipe.step).map_err(|_| Error::Graph)?;
    if recipe.graph != canonical.graph
        || recipe.inputs.groups != canonical.inputs.groups
        || recipe.outputs != canonical.outputs
    {
        return Err(Error::Modified);
    }
    let global = &recipe.graph;
    let mut parts = Vec::new();
    let mut start = global.input_len;
    let mut inputs = BTreeSet::new();
    let mut operations = BASE_COST;
    let mut node = start;
    while node < global.nodes.len() {
        let dependencies = global.nodes[node]
            .dependencies()
            .into_iter()
            .filter(|&id| id < start)
            .collect::<Vec<_>>();
        let additional = dependencies
            .iter()
            .filter(|&&id| !inputs.contains(&id))
            .copied()
            .collect::<BTreeSet<_>>();
        let candidate_operations = operations.plus(node_cost(global.nodes[node]));
        let input_count = inputs.len() + additional.len();
        let candidate = candidate_operations.plus(INPUT_COST.times(input_count));
        let ports = input_count + node + 1 - start;
        if !candidate.supported() || ports > MAX_PORT_WORDS {
            if node == start {
                return Err(Error::Resource);
            }
            let estimate = operations.plus(INPUT_COST.times(inputs.len()));
            parts.push(local_part(global, start, node, estimate)?);
            start = node;
            operations = BASE_COST;
            inputs.clear();
        } else {
            inputs.extend(additional);
            operations = candidate_operations;
            node += 1;
        }
    }
    if start < global.nodes.len() {
        parts.push(local_part(
            global,
            start,
            global.nodes.len(),
            operations.plus(INPUT_COST.times(inputs.len())),
        )?);
    }
    if planner == PacketPlanner::SharedDecodeCostV1 {
        parts = shared_cost::plan_parts(global, &parts)?;
    }
    if parts.is_empty() || parts.len() > part_limit(recipe.step) {
        return Err(Error::Resource);
    }
    let map = |groups: &[(Role, Vec<usize>)]| {
        groups
            .iter()
            .map(|(role, ids)| RoleMap {
                role: *role,
                words: ids.iter().map(|&id| WordRef::for_node(id)).collect(),
            })
            .collect()
    };
    let mut layout = Layout {
        planner,
        step: recipe.step,
        graph_sha256: global.digest().map_err(|_| Error::Graph)?,
        graph_nodes: global.nodes.len(),
        source_words: global.input_len,
        page_count: global.nodes.len().div_ceil(PAGE_WORDS),
        parts,
        sources: map(&recipe.inputs.groups),
        outputs: map(&recipe.outputs),
        canonical_digest: [0; 32],
        control_values: zero_control_values(&canonical)?,
    };
    if layout.page_count > page_limit(recipe.step) {
        return Err(Error::Resource);
    }
    layout.canonical_digest = layout.digest();
    Ok(layout)
}

impl Layout {
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        match self.planner {
            PacketPlanner::ConservativeV1 => {
                h.update(b"PRIVATE-TINY792-PAGED-NUMERICAL-LAYOUT-v1\0");
            }
            PacketPlanner::SharedDecodeCostV1 => {
                h.update(b"PRIVATE-TINY792-PAGED-NUMERICAL-LAYOUT-SHARED-COST-v1\0");
                h.update(shared_cost::COST_POLICY);
            }
        }
        h.update(COST_POLICY);
        h.update(self.graph_sha256);
        let mut word = |n: usize| h.update((n as u64).to_le_bytes());
        for n in [
            PAGE_WORDS,
            part_limit(self.step),
            MAX_LOCAL_WIRES,
            MAX_KERNEL_CHUNKS,
            MAX_PORT_WORDS,
            self.graph_nodes,
            self.source_words,
            self.page_count,
            self.parts.len(),
        ] {
            word(n);
        }
        drop(word);
        for part in &self.parts {
            for n in [
                part.first_node,
                part.end_node,
                part.input_nodes.len(),
                part.port_nodes.len(),
                part.estimated.wires,
                part.estimated.linear,
                part.estimated.mul,
                part.estimated.bytes,
            ] {
                h.update((n as u64).to_le_bytes());
            }
            for &n in part.input_nodes.iter().chain(&part.port_nodes) {
                h.update((n as u64).to_le_bytes());
            }
            h.update(part.graph.digest().unwrap_or([0; 32]));
        }
        for maps in [&self.sources, &self.outputs] {
            h.update((maps.len() as u64).to_le_bytes());
            for map in maps {
                let role = tiny::role_specs()
                    .iter()
                    .position(|s| s.role == map.role)
                    .unwrap_or(usize::MAX);
                h.update((role as u64).to_le_bytes());
                h.update((map.words.len() as u64).to_le_bytes());
                for w in &map.words {
                    h.update((w.page as u64).to_le_bytes());
                    h.update((w.offset as u64).to_le_bytes());
                }
            }
        }
        h.finalize().into()
    }
    pub fn validate(&self) -> Result<(), Error> {
        if self.digest() != self.canonical_digest {
            return Err(Error::Modified);
        }
        Ok(())
    }
    pub fn control_values(&self) -> &[u32] {
        &self.control_values
    }
    pub fn page_logical_words(&self, page: usize) -> Result<usize, Error> {
        if page >= self.page_count {
            return Err(Error::Part);
        }
        Ok((self.graph_nodes - page * PAGE_WORDS).min(PAGE_WORDS))
    }
}
fn values_ok(layout: &Layout, words: &[u32]) -> Result<(), Error> {
    layout.validate()?;
    if words.len() != layout.graph_nodes || words.iter().any(|w| w & 0x7f80_0000 == 0x7f80_0000) {
        return Err(Error::Values);
    }
    Ok(())
}
pub fn page_values(layout: &Layout, page: usize, words: &[u32]) -> Result<Vec<B>, Error> {
    values_ok(layout, words)?;
    let count = layout.page_logical_words(page)?;
    let mut values = vec![B::from(0u64); PAGE_WORDS];
    for (out, &raw) in values
        .iter_mut()
        .zip(&words[page * PAGE_WORDS..page * PAGE_WORDS + count])
    {
        *out = B::from(raw);
    }
    Ok(values)
}
pub fn port_values(layout: &Layout, index: usize, words: &[u32]) -> Result<Vec<B>, Error> {
    values_ok(layout, words)?;
    let part = layout.parts.get(index).ok_or(Error::Part)?;
    Ok(part
        .port_nodes
        .iter()
        .map(|&id| B::from(words[id]))
        .collect())
}

pub struct CompiledPart {
    pub compiled: fp32_graph::Compiled,
    pub groups: Vec<(String, Vec<usize>)>,
}
pub fn approved_part(
    layout: &Layout,
    index: usize,
) -> Result<(Program, Vec<(String, Vec<usize>)>), Error> {
    approved_part_with_lowering(layout, index, fp32_graph::Fp32Lowering::IndependentV1)
}

/// Rebuild exactly the Program selected by a verifier-owned compiler policy.
/// The conservative planner retains its canonical parts under both lowerers.
/// The explicitly selected shared-cost planner requires SharedDecodeV1. Normal
/// packages bind the selected lowerer in their registered Plan and contexts;
/// callers outside that protocol must bind it and the Program independently.
/// This compiles only the requested part, never every part during planning.
pub fn approved_part_with_lowering(
    layout: &Layout,
    index: usize,
    lowering: fp32_graph::Fp32Lowering,
) -> Result<(Program, Vec<(String, Vec<usize>)>), Error> {
    layout.validate()?;
    layout.planner.validate_lowering(lowering)?;
    let part = layout.parts.get(index).ok_or(Error::Part)?;
    let input = part
        .input_nodes
        .iter()
        .map(|&id| layout.control_values[id])
        .collect::<Vec<_>>();
    let compiled = part
        .graph
        .compile_with_lowering(&input, lowering)
        .map_err(|_| Error::Resource)?;
    if !part.estimated.bounds(Shape::of(&compiled.circuit.program)) {
        return Err(Error::Resource);
    }
    let wires = compiled
        .input_words
        .iter()
        .chain(&compiled.output_words)
        .map(|w| w.raw)
        .collect::<Vec<_>>();
    if wires.len() != part.port_nodes.len() || wires.len() > MAX_PORT_WORDS {
        return Err(Error::Shape);
    }
    Ok((
        compiled.circuit.program,
        vec![("tiny792-node-ports".into(), wires)],
    ))
}
pub fn template_program(layout: &Layout, index: usize) -> Result<Program, Error> {
    template_program_with_lowering(layout, index, fp32_graph::Fp32Lowering::IndependentV1)
}
/// Exact verifier-approved Program for a registered compiler. Numerical graph,
/// layout and port identities alone do not authorize a different Program.
pub fn template_program_with_lowering(
    layout: &Layout,
    index: usize,
    lowering: fp32_graph::Fp32Lowering,
) -> Result<Program, Error> {
    approved_part_with_lowering(layout, index, lowering).map(|(program, _)| program)
}
/// Compile one packet at a time, requiring its actual Program to equal the
/// independently compiled public zero-control template exactly. The returned
/// group is one concatenated raw input/output port vector, in port_nodes order.
pub fn compile_part(layout: &Layout, index: usize, words: &[u32]) -> Result<CompiledPart, Error> {
    compile_part_with_lowering(
        layout,
        index,
        words,
        fp32_graph::Fp32Lowering::IndependentV1,
    )
}

pub fn compile_part_with_lowering(
    layout: &Layout,
    index: usize,
    words: &[u32],
    lowering: fp32_graph::Fp32Lowering,
) -> Result<CompiledPart, Error> {
    values_ok(layout, words)?;
    let part = layout.parts.get(index).ok_or(Error::Part)?;
    let input = part
        .input_nodes
        .iter()
        .map(|&id| words[id])
        .collect::<Vec<_>>();
    let (expected, expected_groups) = approved_part_with_lowering(layout, index, lowering)?;
    let compiled = part
        .graph
        .compile_with_lowering(&input, lowering)
        .map_err(|_| Error::Resource)?;
    if compiled.circuit.program != expected {
        return Err(Error::Program);
    }
    if !part.estimated.bounds(Shape::of(&compiled.circuit.program)) {
        return Err(Error::Resource);
    }
    for (local, global) in compiled
        .output_words
        .iter()
        .zip(part.first_node..part.end_node)
    {
        if compiled.circuit.witness[local.raw] != B::from(words[global]) {
            return Err(Error::Values);
        }
    }
    let wires = compiled
        .input_words
        .iter()
        .chain(&compiled.output_words)
        .map(|w| w.raw)
        .collect::<Vec<_>>();
    if wires.len() != part.port_nodes.len() || wires.len() > MAX_PORT_WORDS {
        return Err(Error::Shape);
    }
    let groups = vec![("tiny792-node-ports".into(), wires)];
    if groups != expected_groups {
        return Err(Error::Program);
    }
    Ok(CompiledPart { compiled, groups })
}

#[cfg(test)]
mod registered_lowering_tests {
    use super::*;
    use fp32_graph::Fp32Lowering;

    // Small compiler-only fixture. Production planning still reconstructs the
    // pinned 792-parameter recipe; this never creates a public package statement.
    fn compiler_fixture(step: tiny::ExecutionStep) -> Layout {
        let mut graph = Graph::new(2);
        let add = graph.operation(Op::Add, 0, Some(1), None);
        let mul = graph.operation(Op::Mul, 0, Some(add), None);
        let fma = graph.operation(Op::Fma, mul, Some(0), Some(1));
        graph.outputs = vec![add, mul, fma];
        let estimate = graph.nodes[2..]
            .iter()
            .fold(BASE_COST.plus(INPUT_COST.times(2)), |cost, &node| {
                cost.plus(node_cost(node))
            });
        let part = local_part(&graph, 2, graph.nodes.len(), estimate).unwrap();
        let mut layout = Layout {
            planner: PacketPlanner::ConservativeV1,
            step,
            graph_sha256: graph.digest().unwrap(),
            graph_nodes: graph.nodes.len(),
            source_words: 2,
            page_count: 1,
            parts: vec![part],
            sources: Vec::new(),
            outputs: Vec::new(),
            canonical_digest: [0; 32],
            control_values: graph.eval(&[0, 0]).unwrap(),
        };
        layout.canonical_digest = layout.digest();
        layout
    }

    #[test]
    fn registered_lowerers_keep_layout_ports_and_legacy_program() {
        for step in [
            tiny::ExecutionStep::Fresh,
            tiny::ExecutionStep::CarriedSecond,
        ] {
            let layout = compiler_fixture(step);
            let digest = layout.digest();
            let old = approved_part(&layout, 0).unwrap();
            let explicit =
                approved_part_with_lowering(&layout, 0, Fp32Lowering::IndependentV1).unwrap();
            let shared =
                approved_part_with_lowering(&layout, 0, Fp32Lowering::SharedDecodeV1).unwrap();
            assert_eq!(old, explicit);
            assert_ne!(old.0.digest(), shared.0.digest());
            assert!(shared.0.wires < old.0.wires);
            assert_eq!(old.1[0].1.len(), shared.1[0].1.len());
            assert_eq!(shared.1[0].1.len(), layout.parts[0].port_nodes.len());
            assert_eq!(template_program(&layout, 0).unwrap(), old.0);
            assert_eq!(
                template_program_with_lowering(&layout, 0, Fp32Lowering::SharedDecodeV1).unwrap(),
                shared.0
            );
            assert_eq!(layout.digest(), digest);
        }
    }

    #[test]
    fn registered_shared_part_is_value_independent_and_rejects_changed_outputs() {
        let layout = compiler_fixture(tiny::ExecutionStep::Fresh);
        let (expected, groups) =
            approved_part_with_lowering(&layout, 0, Fp32Lowering::SharedDecodeV1).unwrap();
        for inputs in [
            [1.25f32.to_bits(), 0.5f32.to_bits()],
            [0, 0x8000_0000],
            [2f32.to_bits(), 2f32.to_bits()],
        ] {
            let values = layout.parts[0].graph.eval(&inputs).unwrap();
            let compiled =
                compile_part_with_lowering(&layout, 0, &values, Fp32Lowering::SharedDecodeV1)
                    .unwrap();
            assert_eq!(compiled.compiled.circuit.program, expected);
            assert_eq!(compiled.groups, groups);
            compiled.compiled.circuit.check().unwrap();
            let mut altered = values;
            altered[2] ^= 1;
            assert!(matches!(
                compile_part_with_lowering(&layout, 0, &altered, Fp32Lowering::SharedDecodeV1),
                Err(Error::Values)
            ));
        }
        let mut altered = layout;
        altered.parts[0].port_nodes.swap(0, 1);
        assert!(matches!(
            approved_part_with_lowering(&altered, 0, Fp32Lowering::SharedDecodeV1),
            Err(Error::Modified)
        ));
    }
}

#[cfg(test)]
mod native_ftz_node_cost_tests {
    use super::*;
    #[test]
    fn native_ftz_public_node_cost_bounds_independent_programs() {
        for (op, input) in [
            (Op::NativeMul, vec![0x3f7fffff, 0x00800000]),
            (Op::NativeDiv, vec![0x00ffffff, 0x40000000]),
            (Op::NativeFma, vec![0x3f7fffff, 0x00800000, 0]),
        ] {
            let mut graph = Graph::new(input.len());
            let out = graph.operation(op, 0, Some(1), (input.len() == 3).then_some(2));
            graph.outputs = vec![out];
            let bound = BASE_COST
                .plus(INPUT_COST.times(input.len()))
                .plus(node_cost(graph.nodes[out]));
            let compiled = graph.compile(&input).unwrap();
            compiled.circuit.check().unwrap();
            let actual = Shape::of(&compiled.circuit.program);
            eprintln!(
                "NATIVE_FTZ_NODE_SHAPE op={op:?} inputs={} full={actual:?} bound={bound:?}",
                input.len()
            );
            assert!(bound.bounds(actual));
        }
    }
}
