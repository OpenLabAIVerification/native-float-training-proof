//! Value-independent computational provenance; membership guards are not
//! producers. This is an admission/review ledger, not a cryptographic proof.
use super::*;
use crate::private_training::{
    deepseek_trace_binding::projection::{ProjectionPlan, Relation},
    fp32_graph::{Graph, Node},
};
struct Step {
    known: Vec<bool>,
    projections: Vec<(ProjectionPlan, Statement)>,
    optimizer: Option<Statement>,
}
pub(super) struct Coverage {
    steps: [Step; 2],
    total: usize,
    source_words: usize,
    obligations: usize,
    layout: Value,
    records: [Value; 2],
    state_producers: [coverage_state::Producers; 2],
    public_produced: usize,
    rng_produced: usize,
}
fn anchor_trace_indices(s: &Statement, record: &Value) -> Result<Vec<Option<usize>>, String> {
    let mut pages = BTreeMap::new();
    for p in record["trace_commitment"]["pages"]
        .as_array()
        .ok_or("coverage pages")?
    {
        pages.insert(
            binding::parse_root(&p["native"])?.commitment.root,
            (
                binding::number(&p["offset"])?,
                binding::number(&p["count"])?,
            ),
        );
    }
    let origins = s
        .originals
        .iter()
        .map(|o| pages.get(&o.root.commitment.root).copied())
        .collect::<Vec<_>>();
    s.anchors
        .iter()
        .map(|a| {
            let page = origins.get(a.origin).ok_or("coverage anchor original")?;
            Ok(page.and_then(|(offset, count)| {
                if a.index >= 24 && a.index < 24 + count {
                    Some(offset + a.index - 24)
                } else {
                    None
                }
            }))
        })
        .collect()
}
struct ClauseIndex {
    trace: BTreeMap<(usize, usize), BTreeSet<usize>>,
    original: BTreeSet<(usize, [u8; 32], usize)>,
}
impl ClauseIndex {
    fn new(s: &Statement, records: &[Value; 2]) -> Result<Self, String> {
        let mut result = Self {
            trace: BTreeMap::new(),
            original: BTreeSet::new(),
        };
        for (step, record) in records.iter().enumerate() {
            for (a, index) in s.anchors.iter().zip(anchor_trace_indices(s, record)?) {
                if let Some(i) = index {
                    result
                        .trace
                        .entry((step + 1, i))
                        .or_default()
                        .insert(a.node);
                }
            }
        }
        for a in &s.anchors {
            let o = &s.originals[a.origin];
            if o.prefix.is_empty() {
                result
                    .original
                    .insert((a.node, o.root.commitment.root, a.index));
            }
        }
        Ok(result)
    }
    fn at(&self, step: usize, index: usize) -> Option<&BTreeSet<usize>> {
        self.trace.get(&(step, index))
    }
}
fn cell_index(layout: &Value, c: &trace::Cell) -> Result<usize, String> {
    let es = layout["entries"]
        .as_array()
        .ok_or("coverage layout entries")?;
    let e = es
        .iter()
        .find(|v| v["semantic_id"] == c.semantic_id)
        .ok_or("coverage semantic ID")?;
    if c.element >= binding::number(&e["count"])?
        || c.trace_index != binding::number(&e["offset"])? + c.element
    {
        return Err("coverage typed Cell map".into());
    }
    Ok(c.trace_index)
}
fn obligation(
    state: &RegisteredStateBindings,
    indexes: &BTreeMap<String, ClauseIndex>,
    step: usize,
    b: &boundary::OriginalBinding,
    out: bool,
) -> Result<(), String> {
    let role = b.object.label();
    let suffix = match b.object {
        boundary::OriginalObject::Masters
        | boundary::OriginalObject::MomentM
        | boundary::OriginalObject::MomentV => "private-copies",
        boundary::OriginalObject::Rng => "rng",
        _ => "public",
    };
    let index = indexes
        .get(&format!("state.{suffix}.step{step}"))
        .ok_or("required original source clause")?;
    let tc = cell_index(state.layout(), &b.cell)?;
    let nodes = index
        .at(step, tc)
        .ok_or_else(|| format!("missing original {role} boundary anchor"))?;
    if matches!(
        b.object,
        boundary::OriginalObject::Masters
            | boundary::OriginalObject::MomentM
            | boundary::OriginalObject::MomentV
            | boundary::OriginalObject::Rng
    ) {
        let private = if out {
            &state.records()[step - 1]["outgoing_private"]
        } else {
            incoming(state, step)
        };
        let root = binding::parse_root(&private[role])?;
        if !nodes.iter().any(|&node| {
            index
                .original
                .contains(&(node, root.commitment.root, b.original_element))
        }) {
            return Err(format!(
                "original {role} boundary lacks SAME-cell native-root equality"
            ));
        }
    }
    Ok(())
}
impl Coverage {
    pub(super) fn new(
        state: &RegisteredStateBindings,
        components: &[(String, Statement)],
        b: &boundary::BoundaryRecipe,
    ) -> Result<Self, String> {
        let (_, total) = binding::entries(state.layout())?;
        if total != 152646 {
            return Err("whole provenance fixed trace census".into());
        }
        let empty = || Step {
            known: vec![false; total],
            projections: Vec::new(),
            optimizer: None,
        };
        let mut result = Self {
            steps: [empty(), empty()],
            total,
            source_words: 0,
            obligations: 0,
            layout: state.layout().clone(),
            records: state.records().clone(),
            state_producers: [
                coverage_state::Producers::from_approved(state, components, 1)?,
                coverage_state::Producers::from_approved(state, components, 2)?,
            ],
            public_produced: 0,
            rng_produced: 0,
        };
        let source_coverage = state.original_source_coverage()?;
        let indexes = components
            .iter()
            .map(|(id, s)| Ok((id.clone(), ClauseIndex::new(s, state.records())?)))
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        if source_coverage["metadata_only"] != true
            || source_coverage["layout_sha256"] != trace::LAYOUT_SHA256
        {
            return Err("state coverage metadata identity".into());
        }
        for step in 1..=2 {
            for binding in &b.original_sources {
                obligation(state, &indexes, step, binding, false)?;
                result.obligations += 1;
            }
            for binding in &b.outgoing_state {
                obligation(state, &indexes, step, binding, true)?;
                result.obligations += 1;
            }
            let sources = &source_coverage["steps"][step - 1]["sources"];
            let names = [
                "masters",
                "m",
                "v",
                "counters",
                "publicTokens",
                "publicMask",
                "rng",
                "lr",
            ];
            if sources.as_object().ok_or("whole sources object")?.len() != names.len() {
                return Err("whole source role census".into());
            }
            for name in names {
                let role = &sources[name];
                let id = role["rule"].as_str().ok_or("whole source rule")?;
                if id.contains("storage") {
                    return Err("storage membership is not a numerical source producer".into());
                }
                let s = indexes.get(id).ok_or("required source clause absent")?;
                for entry in role["cells"].as_array().ok_or("source cell ranges")? {
                    let semantic = entry["semantic_id"].as_str().ok_or("source semantic ID")?;
                    let actual = result.layout["entries"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|e| e["semantic_id"] == semantic)
                        .ok_or("source layout cell")?;
                    for key in ["offset", "count", "dtype"] {
                        if entry[key] != actual[key] {
                            return Err(
                                "state source metadata does not match approved layout".into()
                            );
                        }
                    }
                    let offset = binding::number(&entry["offset"])?;
                    let count = binding::number(&entry["count"])?;
                    for i in offset..offset + count {
                        if s.at(step, i).is_none() {
                            return Err(
                                "state source coverage has no required clause anchor".into()
                            );
                        }
                        if !result.steps[step - 1].known[i] {
                            result.steps[step - 1].known[i] = true;
                            result.source_words += 1;
                        }
                    }
                }
            }
            let (public, rng) =
                result.state_producers[step - 1].apply(&mut result.steps[step - 1].known)?;
            result.public_produced += public;
            result.rng_produced += rng;
        }
        Ok(result)
    }
    pub(super) fn native(&mut self, step: usize, cases: &[trace::Case]) -> Result<(), String> {
        if !(1..=2).contains(&step) || cases.len() != 47 {
            return Err("coverage fixed native47".into());
        }
        for c in cases {
            for cell in c.inputs.iter().chain(c.claims.iter().map(|v| &v.cell)) {
                cell_index(&self.layout, cell)?;
            }
        }
        Ok(())
    }
    pub(super) fn numeric(
        &mut self,
        step: usize,
        projection: &[Statement],
        opt: &Statement,
    ) -> Result<(), String> {
        if projection.len() != 7 || self.steps[step - 1].optimizer.is_some() {
            return Err("coverage exact numerical component inventory".into());
        }
        self.steps[step - 1].projections = projection
            .iter()
            .enumerate()
            .map(|(p, s)| Ok((ProjectionPlan::for_projection(p)?, s.clone())))
            .collect::<Result<Vec<_>, String>>()?;
        self.steps[step - 1].optimizer = Some(opt.clone());
        Ok(())
    }
    pub(super) fn finish(
        mut self,
        cases: &[trace::Case],
        boundary: &boundary::BoundaryRecipe,
    ) -> Result<Value, String> {
        let mut reports = Vec::new();
        for step in 1..=2 {
            let record = &self.records[step - 1];
            let state = &mut self.steps[step - 1];
            let mut passes = 0;
            loop {
                let before = state.known.iter().filter(|&&v| v).count();
                for case in cases {
                    let inputs = case
                        .inputs
                        .iter()
                        .map(|c| state.known[c.trace_index])
                        .collect::<Vec<_>>();
                    let nodes = graph_known(&case.graph, &inputs)?;
                    for claim in &case.claims {
                        if nodes[claim.node] && !boundary::is_source_type_guard(case, claim) {
                            state.known[claim.cell.trace_index] = true;
                        }
                    }
                }
                for (plan, s) in &state.projections {
                    projection_known(plan, s, record, &mut state.known)?;
                }
                graph_statement_known(
                    state
                        .optimizer
                        .as_ref()
                        .ok_or("whole optimizer inventory")?,
                    record,
                    &mut state.known,
                )?;
                passes += 1;
                let after = state.known.iter().filter(|&&v| v).count();
                if after == before {
                    break;
                }
                if passes > self.total {
                    return Err("provenance fixed-point nontermination".into());
                }
            }
            let mut required = BTreeSet::new();
            for c in &boundary.required_sinks {
                required.insert(cell_index(&self.layout, c)?);
            }
            // Every forward/VJP projection source and every optimizer gradient
            // source is a required interface, even if a malformed frontier made
            // the final loss accidentally independent of a declared component.
            for (_, s) in &state.projections {
                for (a, index) in s.anchors.iter().zip(anchor_trace_indices(s, record)?) {
                    if a.node < s.graph.input_len {
                        if let Some(i) = index {
                            required.insert(i);
                        }
                    }
                }
            }
            let opt = state.optimizer.as_ref().unwrap();
            for (a, index) in opt.anchors.iter().zip(anchor_trace_indices(opt, record)?) {
                if a.node < opt.graph.input_len {
                    if let Some(i) = index {
                        required.insert(i);
                    }
                }
            }
            let missing = required
                .iter()
                .filter(|&&i| !state.known[i])
                .copied()
                .collect::<BTreeSet<_>>();
            let mut frontier = Vec::new();
            for e in self.layout["entries"].as_array().unwrap() {
                let offset = binding::number(&e["offset"])?;
                let count = binding::number(&e["count"])?;
                let n = missing.range(offset..offset + count).count();
                if n > 0 {
                    frontier.push(json!({"semantic_id":e["semantic_id"],"role":e["role"],"unresolved_words":n}));
                }
            }
            reports.push(json!({"step":step,"passes":passes,"declared_trace_words":self.total,
                "computationally_reachable_words":state.known.iter().filter(|&&v|v).count(),"required_interface_words":required.len(),
                "unresolved_required_words":missing.len(),"required_interfaces_closed":missing.is_empty(),"unresolved_required_frontier":frontier}));
        }
        Ok(
            json!({"schema":"deepseek-required-numerical-provenance-v1","policy_sha256":binding::sha(POLICY),
            "metadata_only":true,"value_independent":true,"storage_guards_are_producers":false,
            "original_source_words":self.source_words,"original_boundary_obligations":self.obligations,
            "state_rule_new_reachable_words":{"public_constants":self.public_produced,"derived_rng":self.rng_produced},"steps":reports,
            "required_interfaces_closed":reports.iter().all(|v|v["required_interfaces_closed"]==true),
            "all_trace_verified":false,"raw_code_and_i64_capture_bridge_verified":false,"whole_training_verified":false}),
        )
    }
}
fn graph_known(graph: &Graph, input: &[bool]) -> Result<Vec<bool>, String> {
    if input.len() != graph.input_len {
        return Err("provenance graph input inventory".into());
    }
    let mut out = Vec::with_capacity(graph.nodes.len());
    for (n, node) in graph.nodes.iter().enumerate() {
        let known = match node {
            Node::Input { index } => *input.get(*index).ok_or("provenance graph input index")?,
            _ => {
                let deps = node.dependencies();
                if deps.iter().any(|&i| i >= n) {
                    return Err("provenance graph topology".into());
                }
                deps.iter().all(|&i| out[i])
            }
        };
        out.push(known);
    }
    Ok(out)
}
fn source_known(s: &Statement, record: &Value, trace: &[bool]) -> Result<Vec<bool>, String> {
    let mut known = vec![false; s.graph.input_len];
    for (a, index) in s.anchors.iter().zip(anchor_trace_indices(s, record)?) {
        if a.node < known.len() {
            if let Some(i) = index {
                known[a.node] |= trace[i];
            } else if s.originals[a.origin].prefix.is_empty() {
                known[a.node] = true;
            }
        }
    }
    Ok(known)
}
fn publish(
    s: &Statement,
    record: &Value,
    nodes: &[bool],
    trace: &mut [bool],
) -> Result<(), String> {
    for (a, index) in s.anchors.iter().zip(anchor_trace_indices(s, record)?) {
        if *nodes.get(a.node).ok_or("provenance anchor node")? {
            if let Some(i) = index {
                trace[i] = true;
            }
        }
    }
    Ok(())
}
fn graph_statement_known(s: &Statement, record: &Value, trace: &mut [bool]) -> Result<(), String> {
    let input = source_known(s, record, trace)?;
    let nodes = graph_known(&s.graph, &input)?;
    publish(s, record, &nodes, trace)
}
fn projection_known(
    plan: &ProjectionPlan,
    s: &Statement,
    record: &Value,
    trace: &mut [bool],
) -> Result<(), String> {
    let input = source_known(s, record, trace)?;
    if input.len() != plan.source_words {
        return Err("provenance projection source order".into());
    }
    let mut known = vec![false; plan.cells + 1];
    known[..input.len()].copy_from_slice(&input);
    known[plan.cells] = true;
    for stage in &plan.stages {
        match &stage.relation {
            Relation::Graph { graph, .. } => {
                let input = stage.inputs.iter().map(|&i| known[i]).collect::<Vec<_>>();
                let nodes = graph_known(graph, &input)?;
                for (n, &cell) in stage.node_cells.iter().enumerate() {
                    known[cell] |= nodes[n];
                }
            }
            Relation::Dot { .. } => {
                let ready = stage.inputs.iter().all(|&i| known[i]);
                for &cell in &stage.outputs {
                    known[cell] |= ready;
                }
            }
        }
    }
    publish(s, record, &known, trace)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dependencies_require_all_inputs() {
        let mut g = Graph::new(2);
        let n = g.assert_equal(0, 1);
        g.outputs = vec![n];
        assert!(!graph_known(&g, &[true, false]).unwrap()[n]);
        assert!(graph_known(&g, &[true, true]).unwrap()[n]);
    }
    #[test]
    fn constants_do_not_require_private_values() {
        let mut g = Graph::new(1);
        let k = g.constant(0);
        g.outputs = vec![k];
        let known = graph_known(&g, &[false]).unwrap();
        assert!(known[k]);
        assert!(!known[0]);
    }
}
