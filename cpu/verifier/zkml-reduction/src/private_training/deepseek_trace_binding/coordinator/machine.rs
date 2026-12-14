//! Extension boundary for verifier-owned raw-u32/state/copy recipes. A machine
//! is compiled into the verifier binary; no machine/Program is parsed from a
//! prover payload. Its compiler must constrain every declared32-bit cell and
//! return fixed public topology under the approved control assignment.
use super::*;
use crate::private_training::{
    arithmetic::Circuit,
    deepseek_trace_binding::planner::Part,
    tiny_transformer_layout::{BASE_COST, Shape, node_cost},
};
use std::sync::Arc;
pub trait ApprovedMachine: Send + Sync {
    fn identity(&self) -> Result<Value, String>;
    fn plan(&self) -> Result<Plan, String>;
    fn public_control_inputs(&self) -> Result<Vec<u32>, String>;
    fn evaluate(&self, input: &[u32]) -> Result<Vec<u32>, String>;
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String>;
}
#[derive(Clone)]
pub struct Recipe {
    pub machine: Arc<dyn ApprovedMachine>,
    pub original_plan: Plan,
}
fn check_plan(plan: &Plan, node_cap: usize) -> Result<(), String> {
    super::super::unhex(&plan.graph_sha256)?;
    super::super::unhex(&plan.policy_sha256)?;
    if plan.nodes == 0
        || plan.nodes >= node_cap
        || plan.inputs > plan.nodes
        || plan.parts.is_empty()
        || plan.parts.len() > 65536
        || plan.outputs.iter().any(|&i| i >= plan.nodes)
    {
        return Err("approved-machine public admission".into());
    }
    let mut at = plan.inputs;
    for p in &plan.parts {
        if p.first != at
            || p.end <= at
            || p.end > plan.nodes
            || p.sources.iter().any(|&i| i >= p.first)
            || p.ports
                != p.sources
                    .iter()
                    .copied()
                    .chain(p.first..p.end)
                    .collect::<Vec<_>>()
            || p.ports.len() + 1 > ROW
            || !p.estimated.supported()
        {
            return Err("approved-machine packet coverage/cap".into());
        }
        at = p.end;
    }
    if at != plan.nodes {
        return Err("approved-machine fullcell coverage".into());
    }
    Ok(())
}
impl Statement {
    pub fn new_machine_streaming(
        machine: Arc<dyn ApprovedMachine>,
        originals: Vec<Origin>,
        anchors: Vec<Anchor>,
        binding: Value,
        limits: streaming::Limits,
    ) -> Result<Self, String> {
        Self::build_machine_streaming(machine, originals, anchors, binding, limits, false)
    }
    pub(super) fn build_machine_streaming(
        machine: Arc<dyn ApprovedMachine>,
        originals: Vec<Origin>,
        anchors: Vec<Anchor>,
        binding: Value,
        limits: streaming::Limits,
        training_aggregate: bool,
    ) -> Result<Self, String> {
        let identity = machine.identity()?;
        canonical(&identity)?;
        let private_training = identity["assembly_policy"] == bundle::PRIVATE_TRAINING_ASSEMBLY;
        if !training_aggregate
            && (identity["assembly_policy"] == "verifier-owned-fixed119-training-2tib-v1" || private_training)
        {
            return Err("training aggregate identity requires dedicated admission".into());
        }
        if training_aggregate
            && (identity["schema"] != "deepseek-fixed-recipe-bundle-v1"
                || (if private_training {
                    identity["required_components"].as_array().map(Vec::len) != Some(126)
                } else {
                    identity["assembly_policy"] != "verifier-owned-fixed119-training-2tib-v1"
                        || identity["required_components"].as_array().map(Vec::len) != Some(119)
                }))
        {
            return Err("fixed119 training aggregate machine identity".into());
        }
        let original_plan = machine.plan()?;
        check_plan(&original_plan, if private_training {
            bundle::PRIVATE_TRAINING_NODE_CAP
        } else {
            crate::private_training::fp32_graph::MAX_GRAPH_NODES
        })?;
        if originals.is_empty() || originals.len() > 64 || anchors.len() > 1 << 20 {
            return Err("machine original/anchor admission".into());
        }
        let mut roots = BTreeSet::new();
        for o in &originals {
            if o.root.variables != 15
                || !o.root.commitment.hide
                || o.prefix.len() > 24
                || !roots.insert(o.root.commitment.root)
            {
                return Err("machine original inventory".into());
            }
            pcs::geometry(&o.root).map_err(|_| "machine original geometry")?;
        }
        let mut ids = BTreeSet::new();
        let mut triples = BTreeSet::new();
        let mut nodes = BTreeSet::new();
        for a in &anchors {
            if a.id.is_empty()
                || a.id.len() > 2048
                || !ids.insert(a.id.clone())
                || !triples.insert((a.node, a.origin, a.index))
                || a.node >= original_plan.nodes
                || a.origin >= originals.len()
                || a.index >= ROW
            {
                return Err("machine anchor inventory".into());
            }
            nodes.insert(a.node);
        }
        if (0..original_plan.inputs).any(|i| !nodes.contains(&i))
            || original_plan.outputs.iter().any(|i| !nodes.contains(i))
        {
            return Err("missing required machine source/output anchor".into());
        }
        let input = machine.public_control_inputs()?;
        if input.len() != original_plan.inputs {
            return Err("machine publiccontrols".into());
        }
        let mut controls = machine.evaluate(&input)?;
        if controls.len() != original_plan.nodes
            || controls.get(..input.len()) != Some(input.as_slice())
        {
            return Err("machine publiccontrolcell inventory".into());
        }
        let mut plan = original_plan.clone();
        let one = plan.nodes;
        plan.nodes += 1;
        plan.parts.push(Part {
            first: one,
            end: one + 1,
            sources: Vec::new(),
            ports: vec![one],
            estimated: BASE_COST.plus(node_cost(Node::Const { bits: 1 })),
        });
        controls.push(1);
        let mut graph = Graph::new(plan.inputs);
        for _ in plan.inputs..one {
            graph.constant(0);
        }
        graph.constant(1);
        graph.outputs = plan.outputs.clone();
        let s = Self {
            graph,
            plan,
            original_graph_digest: sha(&canonical(&identity)?),
            originals,
            anchors,
            controls,
            binding,
            one,
            streaming: Some(limits),
            training_aggregate,
            hybrid: None,
            machine: Some(Recipe {
                machine,
                original_plan,
            }),
        };
        s.schedule_inner()?;
        Ok(s)
    }
    pub(super) fn machine_plan_digest(&self) -> Result<String, String> {
        let r = self.machine.as_ref().ok_or("machine recipe")?;
        Ok(sha(&canonical(
            &json!({"identity":r.machine.identity()?,"parts":self.plan.parts.iter().map(|p|json!({"first":p.first,"end":p.end,"sources":p.sources,"ports":p.ports,"cost":[p.estimated.wires,p.estimated.linear,p.estimated.mul,p.estimated.bytes]})).collect::<Vec<_>>()}),
        )?))
    }
    pub(super) fn compile_machine_packet(
        &self,
        part: usize,
        values: &[u32],
    ) -> Result<(Circuit, Vec<usize>), String> {
        let r = self.machine.as_ref().ok_or("machine recipe")?;
        let (circuit, wires) = if part == r.original_plan.parts.len() {
            let mut g = Graph::new(0);
            let one = g.constant(1);
            g.outputs = vec![one];
            let c = g
                .compile_with_lowering(
                    &[],
                    crate::private_training::fp32_graph::Fp32Lowering::SharedDecodeV1,
                )
                .map_err(|_| "machine ONE packet")?;
            (
                c.circuit,
                c.output_words.iter().map(|w| w.raw).collect::<Vec<_>>(),
            )
        } else {
            r.machine
                .compile_packet(part, &values[..r.original_plan.nodes])?
        };
        let p = self.plan.parts.get(part).ok_or("machine packet")?;
        if wires.len() != p.ports.len() || !p.estimated.bounds(Shape::of(&circuit.program)) {
            return Err("machine approved ports/cost".into());
        }
        argument::program_chunks(&circuit.program).map_err(|_| "machine native packet caps")?;
        Ok((circuit, wires))
    }
}
