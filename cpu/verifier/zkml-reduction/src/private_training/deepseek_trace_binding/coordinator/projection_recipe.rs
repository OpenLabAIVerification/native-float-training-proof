//! Fixed hybrid projection recipes under the SAME streamed cell/page/anchor
//! coordinator. Graph stages and exact-dot stages share one authenticated cell
//! inventory; no inter-stage recommit can substitute for its mandatory joins.
use super::*;
use crate::private_training::{
    arithmetic::Circuit,
    deepseek_exact_fp8 as exact,
    deepseek_trace_binding::{
        planner::Part,
        projection::{ProjectionPlan, Relation},
    },
    tiny_transformer_layout::{BASE_COST, Shape, node_cost},
};
#[derive(Clone)]
pub struct Recipe {
    pub projection: ProjectionPlan,
    pub packets: Vec<(usize, usize)>,
}
fn flat(projection: &ProjectionPlan) -> Result<(Plan, Vec<(usize, usize)>), String> {
    projection.validate()?;
    let mut parts = Vec::new();
    let mut packets = Vec::new();
    let mut dots = BTreeMap::new();
    for (stage, s) in projection.stages.iter().enumerate() {
        match &s.relation {
            Relation::Graph { graph: _, plan } => {
                for (part, p) in plan.parts.iter().enumerate() {
                    let first = s.node_cells[p.first];
                    let end = s.node_cells[p.end - 1] + 1;
                    let sources = p
                        .sources
                        .iter()
                        .map(|&i| s.node_cells[i])
                        .collect::<Vec<_>>();
                    let ports = p.ports.iter().map(|&i| s.node_cells[i]).collect();
                    parts.push(Part {
                        first,
                        end,
                        sources,
                        ports,
                        estimated: p.estimated,
                    });
                    packets.push((stage, part));
                }
            }
            Relation::Dot { contraction: k } => {
                let estimated = if let Some(&cost) = dots.get(k) {
                    cost
                } else {
                    let c = exact::compile_dot(&vec![0; *k], &vec![0; *k])
                        .map_err(|_| "bounded dot template")?;
                    let cost = Shape::of(&c.circuit.program);
                    dots.insert(*k, cost);
                    cost
                };
                parts.push(Part {
                    first: s.outputs[0],
                    end: s.outputs[0] + 1,
                    sources: s.inputs.clone(),
                    ports: s.inputs.iter().chain(&s.outputs).copied().collect(),
                    estimated,
                });
                packets.push((stage, 0));
            }
        }
    }
    let one = projection.cells;
    parts.push(Part {
        first: one,
        end: one + 1,
        sources: Vec::new(),
        ports: vec![one],
        estimated: BASE_COST.plus(node_cost(Node::Const { bits: 1 })),
    });
    packets.push((usize::MAX, 0));
    let mut at = projection.source_words;
    for p in &parts {
        if p.first != at
            || p.end <= at
            || !p.estimated.supported()
            || p.ports.len() + 1 > ROW
            || p.sources.iter().any(|&i| i >= p.first)
        {
            return Err("hybrid packet coverage/cap".into());
        }
        at = p.end;
    }
    if at != one + 1 {
        return Err("hybrid cell coverage".into());
    }
    Ok((
        Plan {
            graph_sha256: projection.digest()?,
            policy_sha256: sha(super::super::projection::POLICY),
            inputs: projection.source_words,
            nodes: one + 1,
            outputs: projection.outputs.clone(),
            parts,
        },
        packets,
    ))
}
impl Statement {
    pub fn new_projection_streaming(
        projection: ProjectionPlan,
        originals: Vec<Origin>,
        anchors: Vec<Anchor>,
        public_controls: &[u32],
        binding: Value,
        limits: streaming::Limits,
    ) -> Result<Self, String> {
        projection.validate()?;
        if originals.is_empty()
            || originals.len() > 64
            || anchors.len() > 1 << 20
            || public_controls.len() != projection.source_words
        {
            return Err("hybrid statement geometry".into());
        }
        canonical(&binding)?;
        let mut roots = BTreeSet::new();
        for o in &originals {
            if o.root.variables != 15
                || !o.root.commitment.hide
                || o.prefix.len() > 24
                || !roots.insert(o.root.commitment.root)
            {
                return Err("hybrid original root inventory".into());
            }
            pcs::geometry(&o.root).map_err(|_| "hybrid original geometry")?;
        }
        let mut ids = BTreeSet::new();
        let mut copies = BTreeSet::new();
        let mut nodes = BTreeSet::new();
        for a in &anchors {
            if a.id.is_empty()
                || a.id.len() > 2048
                || !ids.insert(a.id.clone())
                || !copies.insert((a.node, a.origin, a.index))
                || a.node >= projection.cells
                || a.origin >= originals.len()
                || a.index >= ROW
            {
                return Err("hybrid anchor inventory".into());
            }
            nodes.insert(a.node);
        }
        if (0..projection.source_words).any(|i| !nodes.contains(&i))
            || projection.outputs.iter().any(|i| !nodes.contains(i))
        {
            return Err("missing required hybrid source/output anchor".into());
        }
        let (plan, packets) = flat(&projection)?;
        let mut controls = projection.evaluate_cells(public_controls)?;
        controls.push(1);
        let mut graph = Graph::new(projection.source_words);
        for _ in projection.source_words..projection.cells {
            graph.constant(0);
        }
        let one = graph.constant(1);
        graph.outputs = projection.outputs.clone();
        let s = Self {
            graph,
            plan,
            original_graph_digest: projection.digest()?,
            originals,
            anchors,
            controls,
            binding,
            one,
            streaming: Some(limits),
            training_aggregate: false,
            machine: None,
            hybrid: Some(Recipe {
                projection,
                packets,
            }),
        };
        s.schedule_inner()?;
        Ok(s)
    }
    pub fn evaluate_inputs(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        if let Some(r) = &self.machine {
            let mut values = r.machine.evaluate(input)?;
            if values.len() != r.original_plan.nodes || values.get(..input.len()) != Some(input) {
                return Err("approved-machine cell evaluation".into());
            }
            values.push(1);
            return Ok(values);
        }
        if let Some(r) = &self.hybrid {
            let mut cells = r.projection.evaluate_cells(input)?;
            cells.push(1);
            Ok(cells)
        } else {
            self.graph
                .eval(input)
                .map_err(|_| "approved Graph evaluation".into())
        }
    }
    pub fn compile_packet(
        &self,
        part: usize,
        values: &[u32],
    ) -> Result<(Circuit, Vec<usize>), String> {
        if values.len() != self.graph.nodes.len() {
            return Err("complete approved cell witness".into());
        }
        if self.machine.is_some() {
            return self.compile_machine_packet(part, values);
        }
        if let Some(r) = &self.hybrid {
            let &(stage, localpart) = r.packets.get(part).ok_or("hybrid packet")?;
            let (circuit, wires, ports) = if stage == usize::MAX {
                let mut g = Graph::new(0);
                let one = g.constant(1);
                g.outputs = vec![one];
                let c = g
                    .compile_with_lowering(
                        &[],
                        crate::private_training::fp32_graph::Fp32Lowering::SharedDecodeV1,
                    )
                    .map_err(|_| "hybrid ONE packet")?;
                (
                    c.circuit,
                    c.output_words.iter().map(|w| w.raw).collect(),
                    vec![self.one],
                )
            } else {
                r.projection
                    .compile_packet(stage, localpart, &values[..r.projection.cells])?
            };
            if ports != self.plan.parts[part].ports
                || !self.plan.parts[part]
                    .estimated
                    .bounds(Shape::of(&circuit.program))
            {
                return Err("hybrid canonical ports/cost".into());
            }
            argument::program_chunks(&circuit.program).map_err(|_| "hybrid packet native cap")?;
            Ok((circuit, wires))
        } else {
            let c = self.plan.compile_part(&self.graph, part, values)?;
            let wires = c
                .input_words
                .iter()
                .chain(&c.output_words)
                .map(|w| w.raw)
                .collect();
            Ok((c.circuit, wires))
        }
    }
    pub(super) fn hybrid_plan_digest(&self) -> Result<String, String> {
        let r = self.hybrid.as_ref().ok_or("hybrid recipe")?;
        Ok(sha(&canonical(
            &json!({"recipe":r.projection.digest()?,"packets":r.packets,"parts":self.plan.parts.iter().map(|p|json!({"first":p.first,"end":p.end,"sources":p.sources,"ports":p.ports,"cost":[p.estimated.wires,p.estimated.linear,p.estimated.mul,p.estimated.bytes]})).collect::<Vec<_>>()}),
        )?))
    }
}
