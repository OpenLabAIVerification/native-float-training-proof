//! Fixed PARTIAL numerical relations bound to original registered private pages.
//! These cases are never a reduced complete-training acceptance inventory.
use super::{
    arithmetic::Circuit,
    deepseek_exact_fp8 as exact,
    deepseek_native_s8::trace,
    deepseek_private_registration::{self as registry, AcceptedRun, GivenRoot, RegistryAuthority},
    deepseek_private_state::{bindings::PrivateStateBindings, optimizer},
    deepseek_trace_binding::{
        self as binding, Origin,
        coordinator::{Anchor, Statement, machine::ApprovedMachine, streaming},
        planner::{Part, Plan},
        projection::{ProjectionPlan, Relation},
    },
    fp32_graph::Graph,
    tiny_transformer_layout::Shape,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub const MAX_BYTES: u64 = 1 << 30;
pub const MAX_EVENTS: usize = 128;
pub const POLICY: &[u8] = b"tiny792-private-fixed-numerical-pilots-v1;current-v2-accepted-two-step-history;all-pilot-sources-and-claims-bound-to-original-registered-pages;fixed-native-row0-lossrow0-E4dot00-Adamcoordinate0-stateconsumer;no-caller-Graph;partial-only-not-whole-training\0";
pub fn ids() -> [&'static str; 5] {
    [
        "native-rms-row0-step1",
        "loss-row0-step1",
        "projection0-forward-dot00-step1",
        "optimizer-coordinate0-step2",
        "state-handoff-master0",
    ]
}
pub fn limits() -> streaming::Limits {
    streaming::Limits {
        max_total_bytes: MAX_BYTES,
        max_events: MAX_EVENTS,
    }
}
// Complete verifier-owned source DAGs are inspected only to obtain the exact
// ancestor relations and root selectors. No Writer/proof uses these limits.
// Every returned partial statement is rebuilt under the small pilot limits.
fn source_construction_limits() -> streaming::Limits {
    streaming::Limits {
        max_total_bytes: 1 << 40,
        max_events: 1 << 20,
    }
}
fn origin(g: &GivenRoot) -> Origin {
    Origin {
        root: g.root.clone(),
        prefix: g.prefix.clone(),
        label: g.label.clone(),
    }
}
fn context(run: &AcceptedRun, id: &str) -> Value {
    json!({"schema":"tiny792-private-fixed-numerical-pilot-context-v1","policy_sha256":binding::sha(POLICY),
        "pilot":id,"profile_id":binding::PROFILE,"registration_digest":run.registration_digest(),
        "record_digests":run.record_digests(),"partial_relation_only":true,
        "whole_training_verified":false,"end_to_end_zero_knowledge_claim":false})
}

struct Map<'a> {
    run: &'a AcceptedRun,
    entries: Vec<binding::Entry>,
    origins: Vec<Origin>,
    roots: BTreeMap<[u8; 32], usize>,
    anchors: Vec<Anchor>,
    seen: BTreeSet<(usize, usize, usize)>,
}
impl<'a> Map<'a> {
    fn new(run: &'a AcceptedRun) -> Result<Self, String> {
        let (entries, count) = binding::entries(run.trace_layout())?;
        if entries.len() != 1949 || count != registry::TRACE_WORDS {
            return Err("numerical pilot current layout census".into());
        }
        Ok(Self {
            run,
            entries,
            origins: vec![],
            roots: BTreeMap::new(),
            anchors: vec![],
            seen: BTreeSet::new(),
        })
    }
    fn object(&mut self, node: usize, object: &GivenRoot, index: usize) -> Result<(), String> {
        if index >= object.message_words.saturating_sub(registry::PREFIX_WORDS) {
            return Err("numerical pilot original word range".into());
        }
        let key = object.root.commitment.root;
        let at = if let Some(&at) = self.roots.get(&key) {
            at
        } else {
            let at = self.origins.len();
            self.origins.push(origin(object));
            self.roots.insert(key, at);
            at
        };
        self.anchor(node, at, registry::PREFIX_WORDS + index);
        Ok(())
    }
    fn anchor(&mut self, node: usize, at: usize, index: usize) {
        if self.seen.insert((node, at, index)) {
            self.anchors.push(Anchor {
                id: format!("fixed-pilot-anchor-{}", self.anchors.len()),
                node,
                origin: at,
                index,
            });
        }
    }
    fn logical(&mut self, node: usize, step: usize, logical: usize) -> Result<(), String> {
        let run = self.run;
        let root = run
            .traces()
            .get(step - 1)
            .and_then(|x| x.get(logical / binding::PAGE_DATA))
            .ok_or("numerical pilot trace page")?;
        self.object(node, root, logical % binding::PAGE_DATA)
    }
    fn cell(&mut self, node: usize, step: usize, cell: &trace::Cell) -> Result<(), String> {
        let entries = self.run.trace_layout()["entries"]
            .as_array()
            .ok_or("numerical pilot entries")?;
        let found = entries
            .iter()
            .zip(&self.entries)
            .filter(|(v, _)| v["semantic_id"] == cell.semantic_id)
            .collect::<Vec<_>>();
        if found.len() != 1
            || cell.element >= found[0].1.count
            || found[0].1.offset + cell.element != cell.trace_index
        {
            return Err("numerical pilot approved Cell changed".into());
        }
        self.logical(node, step, cell.trace_index)
    }
    fn role(
        &mut self,
        node: usize,
        step: usize,
        role: &str,
        index: usize,
        dtype: &str,
        shape: &[usize],
    ) -> Result<(), String> {
        let found = self
            .entries
            .iter()
            .filter(|e| e.role == role)
            .collect::<Vec<_>>();
        if found.len() != 1
            || found[0].dtype != dtype
            || found[0].shape != shape
            || index >= found[0].count
        {
            return Err("numerical pilot fixed role changed".into());
        }
        let logical = found[0].offset + index;
        self.logical(node, step, logical)
    }
    fn graph(self, graph: &Graph, controls: &[u32], binding: Value) -> Result<Statement, String> {
        Statement::new_streaming(
            graph,
            self.origins,
            self.anchors,
            controls,
            binding,
            limits(),
        )
    }
}

/// Keep the exact ancestor DAG of fixed selected claims, cutting only at the
/// explicitly approved authenticated source nodes. No arbitrary slice is read.
fn slice_statement(
    source: &Statement,
    targets: &[usize],
    cuts: &BTreeSet<usize>,
    binding: Value,
) -> Result<Statement, String> {
    if targets.is_empty() || source.machine.is_some() || source.hybrid.is_some() {
        return Err("numerical pilot Graph slicing admission".into());
    }
    let mut external = BTreeSet::new();
    let mut derived = BTreeSet::new();
    let mut pending = targets.to_vec();
    while let Some(n) = pending.pop() {
        if n >= source.graph.nodes.len() {
            return Err("numerical pilot node range".into());
        }
        if n < source.graph.input_len || cuts.contains(&n) {
            external.insert(n);
            continue;
        }
        if derived.insert(n) {
            pending.extend(source.graph.nodes[n].dependencies());
        }
    }
    for &n in external.iter().chain(targets) {
        if !source.anchors.iter().any(|a| a.node == n) {
            return Err("numerical pilot unauthenticated source or target".into());
        }
    }
    let mut graph = Graph::new(external.len());
    let mut remap = vec![usize::MAX; source.graph.nodes.len()];
    for (at, &n) in external.iter().enumerate() {
        remap[n] = at;
    }
    for &n in &derived {
        remap[n] = graph
            .append_node_remapped(source.graph.nodes[n], &remap)
            .map_err(|_| "numerical pilot fixed ancestor remap")?;
    }
    graph.outputs = targets.iter().map(|&n| remap[n]).collect();
    let mut anchors = Vec::new();
    let mut origins = Vec::new();
    let mut origin_map = BTreeMap::new();
    for a in &source.anchors {
        if remap[a.node] == usize::MAX {
            continue;
        }
        let next = if let Some(&i) = origin_map.get(&a.origin) {
            i
        } else {
            let i = origins.len();
            origins.push(source.originals[a.origin].clone());
            origin_map.insert(a.origin, i);
            i
        };
        anchors.push(Anchor {
            id: a.id.clone(),
            node: remap[a.node],
            origin: next,
            index: a.index,
        });
    }
    let controls = external
        .iter()
        .map(|&n| source.controls[n])
        .collect::<Vec<_>>();
    Statement::new_streaming(&graph, origins, anchors, &controls, binding, limits())
}

fn native_source(run: &AcceptedRun, case: &trace::Case, id: &str) -> Result<Statement, String> {
    let mut map = Map::new(run)?;
    for (n, c) in case.inputs.iter().enumerate() {
        map.cell(n, 1, c)?;
    }
    for c in &case.claims {
        map.cell(c.node, 1, &c.cell)?;
    }
    Statement::new_streaming(
        &case.graph,
        map.origins,
        map.anchors,
        &case.public_control_inputs(),
        context(run, id),
        source_construction_limits(),
    )
}
fn native(run: &AcceptedRun, loss: bool) -> Result<Statement, String> {
    let name = if loss {
        "shifted-cross-entropy-and-vjp"
    } else {
        "input-rms-forward"
    };
    let id = if loss { ids()[1] } else { ids()[0] };
    let cases = trace::composition_cases(run.trace_layout())?;
    let found = cases.iter().filter(|c| c.name == name).collect::<Vec<_>>();
    if found.len() != 1 {
        return Err("numerical pilot native case inventory".into());
    }
    let case = found[0];
    let mut targets = Vec::new();
    for c in &case.claims {
        let keep = if loss {
            c.cell.element == 0
                && [
                    "root/e0114:shard_map/body/e0016:sub/out0",
                    "root/e0129:shard_map/body/e0006:add_any/out0",
                ]
                .contains(&c.cell.semantic_id.as_str())
        } else {
            let sid = c.cell.semantic_id.as_str();
            (c.cell.element==0 && ["root/e0079:scan/iter0000/e0012:reduce_sum/out0","root/e0079:scan/iter0000/e0014:add/out0","root/e0079:scan/iter0000/e0015:rsqrt/out0"].contains(&sid))
            || (c.cell.element<8 && ["root/e0079:scan/iter0000/e0019:convert_element_type/out0","root/e0079:scan/iter0000/e0021:mul/out0"].contains(&sid))
            // Retain approved BF16 source membership claims (the gain row).
            || case.inputs.iter().any(|i|i.semantic_id==c.cell.semantic_id && i.element==c.cell.element)
        };
        if keep {
            targets.push(c.node);
        }
    }
    if loss && targets.len() != 2 || !loss && targets.len() < 19 {
        return Err("numerical pilot selected native claims changed".into());
    }
    let source = native_source(run, case, id)?;
    slice_statement(&source, &targets, &BTreeSet::new(), context(run, id))
}

fn adam(run: &AcceptedRun) -> Result<Statement, String> {
    let step = 1;
    let mask = (0..792).map(|i| i < 640 || i >= 728).collect::<Vec<_>>();
    let recipe = optimizer::recipe(step, &mask)?;
    let source = PrivateStateBindings::from_accepted(run)?
        .optimizer_statement(step, source_construction_limits())?
        .statement;
    if source.graph.nodes.get(..recipe.graph.nodes.len()) != Some(recipe.graph.nodes.as_slice()) {
        return Err("numerical pilot optimizer source DAG changed".into());
    }
    let targets = vec![
        recipe.output.masters[0],
        recipe.output.m[0],
        recipe.output.v[0],
        recipe.output.updates[0],
    ];
    slice_statement(
        &source,
        &targets,
        &BTreeSet::from([recipe.output.clipped[0]]),
        context(run, ids()[3]),
    )
}

fn handoff(run: &AcceptedRun) -> Result<Statement, String> {
    let mut graph = Graph::new(2);
    let same = graph.assert_equal(0, 1);
    let bf = graph.bf16_cast(1);
    let bf = graph.flush(bf);
    graph.outputs = vec![same, bf];
    let mut map = Map::new(run)?;
    let state = run.snapshots()[1]
        .get("masters")
        .ok_or("numerical pilot carried master")?;
    map.object(0, state, 0)?;
    map.object(same, state, 0)?;
    map.role(0, 1, "optimizer.masters.updated", 0, "f32", &[792])?;
    for phase in ["forward", "forward-remat"] {
        map.role(
            1,
            2,
            &format!("projection-0.{phase}.master-weight"),
            0,
            "f32",
            &[8, 8],
        )?;
        map.role(
            bf,
            2,
            &format!("projection-0.{phase}.compute-weight-bf16"),
            0,
            "bf16",
            &[8, 8],
        )?;
    }
    map.graph(&graph, &[0, 0], context(run, ids()[4]))
}

#[derive(Clone)]
struct DotEpilogue {
    graph: Graph,
}
impl DotEpilogue {
    fn new() -> Result<Self, String> {
        let p = ProjectionPlan::for_projection(0)?;
        let stage = p
            .stages
            .iter()
            .find(|s| s.label == "forward.epilogue.0.0")
            .ok_or("numerical pilot canonical epilogue")?;
        let Relation::Graph { graph, .. } = &stage.relation else {
            return Err("numerical pilot epilogue kind".into());
        };
        if graph.input_len != 3 || graph.nodes.len() != 12 || graph.outputs != vec![11] {
            return Err("numerical pilot epilogue shape".into());
        }
        let mut graph = graph.clone();
        graph.outputs = vec![4, 5, 6, 7, 8, 9, 11];
        Ok(Self { graph })
    }
    fn compile(&self, input: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        if input.len() != 18 {
            return Err("numerical pilot dot sources".into());
        }
        let mut c = Circuit::new();
        let words = input
            .iter()
            .map(|&v| {
                exact::allocate_word(&mut c, v).map_err(|_| "numerical pilot finite word".into())
            })
            .collect::<Result<Vec<_>, String>>()?;
        let dot = exact::append_dot(&mut c, &words[..8], &words[8..16])
            .map_err(|_| "numerical pilot E4 dot")?;
        let outputs = exact::append_graph(
            &mut c,
            &self.graph,
            &[dot.clone(), words[16].clone(), words[17].clone()],
        )
        .map_err(|_| "numerical pilot dot epilogue")?;
        let ports = words
            .iter()
            .map(|w| w.raw)
            .chain([dot.raw])
            .chain(outputs.iter().map(|w| w.raw))
            .collect();
        Ok((c, ports))
    }
}
impl ApprovedMachine for DotEpilogue {
    fn identity(&self) -> Result<Value, String> {
        Ok(
            json!({"schema":"fixed-private-E4-dot00-epilogue-v1","policy":binding::sha(POLICY),"exact_policy":binding::sha(exact::POLICY),"epilogue_graph":self.graph.digest().map_err(|_|"pilot epilogue digest")?.iter().map(|b|format!("{b:02x}")).collect::<String>()}),
        )
    }
    fn public_control_inputs(&self) -> Result<Vec<u32>, String> {
        let mut x = vec![0; 18];
        x[16] = 1f32.to_bits();
        x[17] = 1f32.to_bits();
        Ok(x)
    }
    fn evaluate(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        if input.len() != 18 {
            return Err("numerical pilot dot input inventory".into());
        }
        let a = input[..8]
            .iter()
            .map(|&v| exact::integer_units(v).map_err(|_| "pilot lhs E4"))
            .collect::<Result<Vec<_>, _>>()?;
        let b = input[8..16]
            .iter()
            .map(|&v| exact::integer_units(v).map_err(|_| "pilot rhs E4"))
            .collect::<Result<Vec<_>, _>>()?;
        let sum = a.iter().zip(b).map(|(&a, b)| a * b).sum::<i64>();
        let dot = exact::round_units(sum).map_err(|_| "numerical pilot exact RNE32")?;
        let values = self
            .graph
            .eval(&[dot, input[16], input[17]])
            .map_err(|_| "numerical pilot dot numeric epilogue")?;
        Ok(input
            .iter()
            .copied()
            .chain([dot])
            .chain(self.graph.outputs.iter().map(|&n| values[n]))
            .collect())
    }
    fn plan(&self) -> Result<Plan, String> {
        let (c, _) = self.compile(&self.public_control_inputs()?)?;
        let estimated = Shape::of(&c.program);
        Ok(Plan {
            graph_sha256: binding::sha(&binding::canonical(&self.identity()?)?),
            policy_sha256: binding::sha(POLICY),
            inputs: 18,
            nodes: 26,
            outputs: (18..26).collect(),
            parts: vec![Part {
                first: 18,
                end: 26,
                sources: (0..18).collect(),
                ports: (0..26).collect(),
                estimated,
            }],
        })
    }
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        if part != 0 || cells.len() != 26 {
            return Err("numerical pilot dot packet inventory".into());
        }
        self.compile(&cells[..18])
    }
}
fn projection(run: &AcceptedRun) -> Result<Statement, String> {
    let machine = DotEpilogue::new()?;
    let mut map = Map::new(run)?;
    for phase in ["forward", "forward-remat"] {
        let p = format!("projection-0.{phase}");
        for i in 0..8 {
            map.role(i, 1, &format!("{p}.lhs-e4-expanded"), i, "f32", &[8, 8])?;
            map.role(8 + i, 1, &format!("{p}.rhs-e4-expanded"), i, "f32", &[8, 8])?;
        }
        map.role(16, 1, &format!("{p}.input-quant.scale"), 0, "f32", &[8, 8])?;
        map.role(17, 1, &format!("{p}.weight-quant.scale"), 0, "f32", &[8, 8])?;
        for (node, field) in [
            (18, "raw-dot-rne32"),
            (19, "lhs-scaled.rne32"),
            (20, "lhs-scaled"),
            (21, "rhs-scaled.rne32"),
            (22, "rhs-scaled"),
            (23, "accumulator.rne32"),
            (24, "accumulator"),
        ] {
            map.role(node, 1, &format!("{p}.{field}"), 0, "f32", &[8, 8])?;
        }
        map.role(25, 1, &format!("{p}.output-bf16"), 0, "bf16", &[8, 8])?;
    }
    Statement::new_machine_streaming(
        Arc::new(machine),
        map.origins,
        map.anchors,
        context(run, ids()[2]),
        limits(),
    )
}

pub struct Pilot {
    pub statement: Statement,
    pub metadata: Value,
}
impl Pilot {
    pub fn check_original_words(&self, words: &[Vec<u32>]) -> Result<Value, String> {
        let s = &self.statement;
        if words.len() != s.originals.len() {
            return Err("numerical pilot original census".into());
        }
        for (o, w) in s.originals.iter().zip(words) {
            if w.len() != 16384 || w.get(..o.prefix.len()) != Some(o.prefix.as_slice()) {
                return Err("numerical pilot original prefix".into());
            }
        }
        let mut inputs = vec![None; s.graph.input_len];
        for a in &s.anchors {
            if a.node < inputs.len() {
                let value = words[a.origin][a.index];
                if inputs[a.node].is_some_and(|old| old != value) {
                    return Err("numerical pilot source disagreement".into());
                }
                inputs[a.node] = Some(value);
            }
        }
        let input = inputs
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or("numerical pilot unbound source")?;
        let values = s.evaluate_inputs(&input)?;
        for a in &s.anchors {
            if values.get(a.node) != words[a.origin].get(a.index) {
                return Err("numerical pilot captured anchor mismatch".into());
            }
        }
        for part in 0..s.plan.parts.len() {
            let (a, ports) = s.compile_packet(part, &values)?;
            let (c, cports) = s.compile_packet(part, &s.controls)?;
            a.check()
                .map_err(|_| "numerical pilot actual constraints")?;
            c.check()
                .map_err(|_| "numerical pilot control constraints")?;
            if a.program != c.program || ports != cports {
                return Err("numerical pilot Program or port mismatch".into());
            }
        }
        Ok(
            json!({"numerical_constraints_valid":true,"different_words":0,"compiled_packets_checked":s.plan.parts.len(),"PCS_authenticated":false,"cryptographic_proof_verified":false,"whole_training_verified":false}),
        )
    }
    pub fn modified_output_rejected(&self, words: &[Vec<u32>]) -> Result<bool, String> {
        self.check_original_words(words)?;
        let node = *self
            .statement
            .graph
            .outputs
            .first()
            .ok_or("numerical pilot output inventory")?;
        let a = self
            .statement
            .anchors
            .iter()
            .find(|a| a.node == node)
            .ok_or("numerical pilot output anchor")?;
        let mut altered = words.to_vec();
        altered[a.origin][a.index] ^= 1;
        Ok(self.check_original_words(&altered).is_err())
    }
}

/// The trusted verifier supplies expected history. The owner dispatcher must
/// separately match it to its frozen history; metadata itself is not authority.
pub fn from_expected(expected: &Value) -> Result<Pilot, String> {
    registry::exact(
        expected,
        &[
            "schema",
            "authority",
            "registration",
            "records",
            "whole_training_verified",
            "end_to_end_zero_knowledge_claim",
            "pilot",
        ],
    )?;
    if expected["schema"] != "tiny792-private-approved-history-v1"
        || expected["whole_training_verified"] != false
        || expected["end_to_end_zero_knowledge_claim"] != false
    {
        return Err("numerical pilot expected scope".into());
    }
    let a = &expected["authority"];
    registry::exact(a, &["registration_digest", "record_digests"])?;
    let ds = a["record_digests"]
        .as_array()
        .ok_or("numerical pilot record digests")?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or("numerical pilot record digest")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let authority = RegistryAuthority::from_independently_approved_digests(
        a["registration_digest"]
            .as_str()
            .ok_or("numerical pilot registration digest")?,
        &ds,
    )?;
    let run = registry::accepted_run(&authority, &expected["registration"], &expected["records"])?;
    if run.training_policy() != Some(&registry::required_training_policy()) {
        return Err("numerical pilot preregistered current training policy".into());
    }
    let id = expected["pilot"]
        .as_str()
        .ok_or("numerical pilot fixed selector")?;
    let s = match id {
        "native-rms-row0-step1" => native(&run, false)?,
        "loss-row0-step1" => native(&run, true)?,
        "projection0-forward-dot00-step1" => projection(&run)?,
        "optimizer-coordinate0-step2" => adam(&run)?,
        "state-handoff-master0" => handoff(&run)?,
        _ => return Err("unapproved numerical pilot".into()),
    };
    if s.plan.nodes > 4096 || s.plan.parts.len() > 64 || s.originals.len() > 16 {
        return Err("numerical pilot fixed size cap".into());
    }
    let schedule = s.schedule()?;
    let pre = streaming::admit(&s, &schedule, &limits())?;
    let scope = match id {
        "native-rms-row0-step1" => "one native RMSNorm row including gain/BF16 source guards",
        "loss-row0-step1" => "first supervised loss row and first logit cotangent only",
        "projection0-forward-dot00-step1" => {
            "one K8 exact E4 dot and canonical FP32 scale/BF16 epilogue; quantization not proved"
        }
        "optimizer-coordinate0-step2" => {
            "one carried AdamW coordinate from committed clipped gradient; global norm/clipping not proved"
        }
        _ => "one carried master weight to actual step2 projection consumer and BF16 compute view",
    };
    let metadata = json!({"schema":"tiny792-private-bounded-numerical-pilot-v1","pilot":id,"scope":scope,"partial_relation_only":true,"policy_sha256":binding::sha(POLICY),"graph_sha256":s.original_graph_digest,"plan_sha256":s.packet_plan_digest()?,"cells":s.plan.nodes,"source_words":s.graph.input_len,"arithmetic_packets":s.plan.parts.len(),"original_allocations":s.originals.len(),"original_anchors":s.anchors.len(),"events":pre.events,"stream_upper_bound":pre.total_bound,"limits":{"max_total_bytes":MAX_BYTES,"max_events":MAX_EVENTS},"whole_training_verified":false,"full_step_verified":false,"all_trace_verified":false,"end_to_end_zero_knowledge_claim":false});
    Ok(Pilot {
        statement: s,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        adamw_native_private_pcs::Root, hash_pcs::LigeroCommitment,
        private_training::fp32_graph::Op,
    };
    #[test]
    fn selectors_are_fixed_and_unique() {
        let x = ids();
        assert_eq!(x.len(), 5);
        assert_eq!(x.into_iter().collect::<BTreeSet<_>>().len(), 5);
    }
    #[test]
    fn expected_does_not_accept_a_program_or_acceptance_flag() {
        for v in [
            json!({"schema":"wrong"}),
            json!({"schema":"tiny792-private-approved-history-v1","authority":{},"registration":{},"records":[],"whole_training_verified":true,"end_to_end_zero_knowledge_claim":false,"pilot":ids()[0]}),
        ] {
            assert!(from_expected(&v).is_err());
        }
    }
    #[test]
    fn exact_dot_case_has_fixed_program_and_output_words() {
        let d = DotEpilogue::new().unwrap();
        let a = d.public_control_inputs().unwrap();
        let mut b = a.clone();
        b[0] = 1f32.to_bits();
        b[8] = 2f32.to_bits();
        let av = d.evaluate(&a).unwrap();
        let bv = d.evaluate(&b).unwrap();
        assert_eq!(av.len(), 26);
        assert_eq!(bv[18], 2f32.to_bits());
        assert_eq!(bv[25], 2f32.to_bits());
        let (c, p) = d.compile_packet(0, &av).unwrap();
        let (e, q) = d.compile_packet(0, &bv).unwrap();
        c.check().unwrap();
        e.check().unwrap();
        assert_eq!(c.program, e.program);
        assert_eq!(p, q);
    }

    fn slice_fixture() -> (Statement, usize, usize, Vec<Vec<u32>>) {
        let mut graph = Graph::new(2);
        let middle = graph.operation(Op::Add, 0, Some(1), None);
        let two = graph.constant(2f32.to_bits());
        let out = graph.operation(Op::Mul, middle, Some(two), None);
        graph.outputs = vec![out];
        let anchors = [(0, 24), (1, 25), (middle, 26), (out, 27)]
            .into_iter()
            .enumerate()
            .map(|(i, (node, index))| Anchor {
                id: format!("synthetic-anchor-{i}"),
                node,
                origin: 0,
                index,
            })
            .collect();
        let source = Statement::new_streaming(
            &graph,
            vec![Origin {
                root: Root {
                    variables: 15,
                    commitment: LigeroCommitment::with_hiding([91; 32], true),
                },
                prefix: vec![100; 24],
                label: "SYNTHETIC-not-PCS-valid".into(),
            }],
            anchors,
            &[1f32.to_bits(), 2f32.to_bits()],
            json!({"scope":"synthetic-ancestor-unit"}),
            limits(),
        )
        .unwrap();
        let mut words = vec![0; 16384];
        words[..24].fill(100);
        words[24..28].copy_from_slice(&[
            1f32.to_bits(),
            2f32.to_bits(),
            3f32.to_bits(),
            6f32.to_bits(),
        ]);
        (source, middle, out, vec![words])
    }
    #[test]
    fn fixed_slice_inputs_and_claims_stay_bound_to_original_cells() {
        let (source, middle, out, words) = slice_fixture();
        let statement = slice_statement(
            &source,
            &[out],
            &BTreeSet::from([middle]),
            json!({"scope":"synthetic-partial-unit"}),
        )
        .unwrap();
        assert_eq!(statement.graph.input_len, 1);
        assert_eq!(
            statement
                .anchors
                .iter()
                .map(|a| a.index)
                .collect::<BTreeSet<_>>(),
            BTreeSet::from([26, 27])
        );
        let pilot = Pilot {
            statement,
            metadata: json!({"partial_relation_only":true}),
        };
        assert_eq!(
            pilot.check_original_words(&words).unwrap()["different_words"],
            0
        );
        assert!(pilot.modified_output_rejected(&words).unwrap());
    }
    #[test]
    fn fixed_slice_refuses_an_unanchored_cut_instead_of_inventing_a_port() {
        let (mut source, middle, out, _) = slice_fixture();
        source.anchors.retain(|a| a.node != middle);
        assert!(slice_statement(&source, &[out], &BTreeSet::from([middle]), json!({})).is_err());
    }
}
