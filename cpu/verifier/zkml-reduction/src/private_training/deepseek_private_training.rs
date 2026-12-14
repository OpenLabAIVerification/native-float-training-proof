//! Fixed complete private two-step CPU relation. Every numerical child and
//! original-root interface is verifier-owned; a submitted component list,
//! caller-supplied Graph, numerical check or producer receipt cannot accept it.
use super::{
    deepseek_native_s8::{boundary, trace},
    deepseek_private_data,
    deepseek_private_registration::{AcceptedRun, GivenRoot},
    deepseek_private_state::bindings::PrivateStateBindings,
    deepseek_trace_binding::{
        self as binding, Origin, canonical,
        coordinator::{Anchor, Statement, streaming},
        sha,
    },
    fp32_graph::{Graph, Node},
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
mod batch;
mod coverage;
mod numerical;
mod projection;

pub const COMPONENTS: usize = 126;
pub const BACKWARD_POLICY: &str = "declared-native-custom-VJP-v1;STE-and-quantized-adjoints;not-the-mathematical-derivative-of-discrete-FP8-casts";
pub const POLICY:&[u8]=b"tiny792-private126-s8-two-step-v2;native-fp32-before-round-ftz-v1;immutable-independent-registration-history;43-original-hiding-allocations;13-private-state-1-data-2-batch-94-native-14-projection-2-privateLR-optimizer;all-noninput-constraints-retained;typed-storage-not-producers;private-data-batch-and-incoming-state-provenance;native-rolled-terminal-label-firsttoken-vs-private-terminalzero-with-zero-mask;one-global-physical-viewforest-and-opening-audit;given-finite-W0-no-seed-to-W0;raw-code-i64-diagnostics-unclaimed;accept-only-independent-complete-reader-and-physicalEOF\0";

pub fn required_ids() -> Vec<String> {
    let mut ids = [
        "private-state.initialization",
        "private-state.initial-moments-zero",
        "private-state.initial-masters-finite",
        "private-state.rng.step1",
        "private-state.rng.step2",
        "private-state.counters.step1",
        "private-state.counters.step2",
        "private-state.lr.step1",
        "private-state.lr.step2",
        "private-state.copies.step1",
        "private-state.copies.step2",
        "private-state.storage.step1",
        "private-state.storage.step2",
        "private-data.full",
        "private-batch.step1",
        "private-batch.step2",
    ]
    .map(str::to_owned)
    .to_vec();
    for step in 1..=2 {
        for case in 0..47 {
            ids.push(format!("numeric.native{case:02}.step{step}"));
        }
        for p in 0..7 {
            ids.push(format!("numeric.projection{p}.step{step}"));
        }
        ids.push(format!("numeric.optimizer792.step{step}"));
    }
    ids
}
fn origin(g: &GivenRoot) -> Origin {
    Origin {
        root: g.root.clone(),
        prefix: g.prefix.clone(),
        label: g.label.clone(),
    }
}
fn component_context(run: &AcceptedRun, id: &str) -> Value {
    json!({"schema":"tiny792-private126-component-context-v1","policy_sha256":sha(POLICY),"profile_id":binding::PROFILE,"run_id":run.run_id(),"registration_digest":run.registration_digest(),"record_digests":run.record_digests(),"layout_sha256":trace::LAYOUT_SHA256,"component":id,"backward_policy":BACKWARD_POLICY,"whole_training_verified":false,"end_to_end_zero_knowledge_claim":false})
}

/// Mathematical source pruning only. Every noninput assertion and domain check
/// survives even when it is outside the ancestry of a declared output.
fn prune_native_sources(case: &trace::Case) -> Result<(trace::Case, Vec<usize>), String> {
    let graph = &case.graph;
    graph
        .validate()
        .map_err(|_| "private native approved graph")?;
    if case.inputs.len() != graph.input_len
        || graph.outputs != case.claims.iter().map(|c| c.node).collect::<Vec<_>>()
    {
        return Err("private native exact Case inventory".into());
    }
    let mut used = vec![false; graph.input_len];
    for node in &graph.nodes[graph.input_len..] {
        for d in node.dependencies() {
            if d < used.len() {
                used[d] = true;
            }
        }
    }
    let used_by_noninput = used.clone();
    for &n in &graph.outputs {
        if n < used.len() {
            used[n] = true;
        }
    }
    let kept = (0..used.len()).filter(|&i| used[i]).collect::<Vec<_>>();
    let mut next = Graph::new(kept.len());
    let mut map = vec![usize::MAX; graph.nodes.len()];
    for (n, &old) in kept.iter().enumerate() {
        map[old] = n;
    }
    for old in graph.input_len..graph.nodes.len() {
        map[old] = next
            .append_node_remapped(graph.nodes[old], &map)
            .map_err(|_| "private native source-pruning topology")?;
    }
    for &old in &kept {
        if !used_by_noninput[old] {
            next.assert_equal(map[old], map[old]);
        }
    }
    next.outputs = graph.outputs.iter().map(|&n| map[n]).collect();
    let mut out = case.clone();
    out.graph = next;
    out.inputs = kept.iter().map(|&n| case.inputs[n].clone()).collect();
    for claim in &mut out.claims {
        claim.node = map[claim.node];
    }
    Ok((out, kept))
}
fn native_statement(
    run: &AcceptedRun,
    step: usize,
    case: &trace::Case,
    limits: streaming::Limits,
) -> Result<Statement, String> {
    let source_graph_sha256 = case
        .graph
        .digest()
        .map_err(|_| "private native source digest")?
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let (case, kept) = prune_native_sources(case)?;
    let controls = case.public_control_inputs();
    case.graph
        .eval(&controls)
        .map_err(|_| "private native public controls")?;
    let (es, total) = binding::entries(run.trace_layout())?;
    if total != 152646 || es.len() != 1949 {
        return Err("private native exact trace census".into());
    }
    let byid = run.trace_layout()["entries"]
        .as_array()
        .ok_or("private native entries")?
        .iter()
        .zip(es)
        .map(|(v, e)| {
            Ok((
                v["semantic_id"]
                    .as_str()
                    .ok_or("private native semantic ID")?
                    .to_owned(),
                e,
            ))
        })
        .collect::<Result<BTreeMap<_, _>, String>>()?;
    let originals = run.traces()[step - 1].iter().map(origin).collect();
    let mut anchors = Vec::new();
    let mut add = |id: String, node: usize, c: &trace::Cell| -> Result<(), String> {
        let e = byid
            .get(&c.semantic_id)
            .ok_or("private native Cell semantic ID")?;
        if c.element >= e.count || c.trace_index != e.offset + c.element {
            return Err("private native Cell mapping".into());
        }
        anchors.push(Anchor {
            id,
            node,
            origin: c.trace_index / binding::PAGE_DATA,
            index: 24 + c.trace_index % binding::PAGE_DATA,
        });
        Ok(())
    };
    for (node, c) in case.inputs.iter().enumerate() {
        add(
            format!("native-input/{node}/{}:{}", c.semantic_id, c.element),
            node,
            c,
        )?;
    }
    for (i, c) in case.claims.iter().enumerate() {
        add(
            format!("native-claim/{i}/{}:{}", c.cell.semantic_id, c.cell.element),
            c.node,
            &c.cell,
        )?;
    }
    let mut context = component_context(run, &case.name);
    context["source_graph_sha256"] = json!(source_graph_sha256);
    context["kept_source_indices"] = json!(kept);
    context["selector_payload"] = case.selector_payload();
    Statement::new_streaming(&case.graph, originals, anchors, &controls, context, limits)
}

#[derive(Clone, Copy)]
enum Kind {
    Graph,
    Projection(usize),
    DerivedMachine,
    ConnectionsOnly,
}
#[derive(Clone)]
struct Component {
    id: String,
    statement: Statement,
    kind: Kind,
    detail: String,
}

pub struct PreparedComponents {
    pub items: Vec<(String, Statement)>,
    pub census: Value,
    pub coverage: Value,
    /// Every raw-data/state/bridge packet plus first/middle/last FP32 packet.
    /// These are numerical validation selectors, not a reduced proof inventory.
    pub numerical_constraint_parts: Vec<usize>,
}

/// Construct the fixed verifier-owned components before checking their joins.
/// Kept private so tests can exercise a damaged assembly at the actual guard.
fn assemble_components(
    run: &AcceptedRun,
    limits: streaming::Limits,
) -> Result<(Vec<Component>, boundary::BoundaryRecipe), String> {
    let state = PrivateStateBindings::from_accepted(run)?;
    let ids = required_ids();
    if state.required_ids() != ids[..13] || ids.len() != COMPONENTS {
        return Err("private126 fixed component order".into());
    }
    let local = streaming::Limits {
        max_total_bytes: limits.max_total_bytes.min(1u64 << 40),
        max_events: limits.max_events,
    };
    let mut cs = Vec::new();
    for id in &ids[..13] {
        let kind = if id.contains(".rng.") || id.contains(".counters.") || id.contains(".lr.") {
            Kind::DerivedMachine
        } else {
            Kind::ConnectionsOnly
        };
        cs.push(Component {
            id: id.clone(),
            statement: state.statement(id, local.clone())?,
            kind,
            detail: id.clone(),
        });
    }
    let data = deepseek_private_data::bindings::statement(
        run,
        deepseek_private_data::bindings::Check::FullRelation,
        local.clone(),
    )?;
    cs.push(Component {
        id: "private-data.full".into(),
        statement: data.statement,
        kind: Kind::DerivedMachine,
        detail: "fixed-private-byte-assembly-octal-earliest-two-windows-labels-mask-loader".into(),
    });
    for step in 1..=2 {
        cs.push(Component {
            id: format!("private-batch.step{step}"),
            statement: batch::statement(run, step, local.clone())?,
            kind: Kind::DerivedMachine,
            detail: "private-batch-to-native-rolled-label-boundary".into(),
        });
    }
    let mut cases = trace::composition_cases(run.trace_layout())?;
    if cases.len() != 44 {
        return Err("private126 native44 inventory".into());
    }
    let boundaries = boundary::recipe(run.trace_layout())?;
    if boundaries.cases.len() != 3 {
        return Err("private126 boundary3 inventory".into());
    }
    cases.extend(boundaries.cases.iter().cloned());
    for step in 1..=2 {
        for (i, case) in cases.iter().enumerate() {
            cs.push(Component {
                id: format!("numeric.native{i:02}.step{step}"),
                statement: native_statement(run, step, case, local.clone())?,
                kind: Kind::Graph,
                detail: case.name.clone(),
            });
        }
        for p in 0..7 {
            let bound = projection::from_accepted(run, step, p, local.clone())?;
            cs.push(Component {
                id: format!("numeric.projection{p}.step{step}"),
                statement: bound.statement,
                kind: Kind::Projection(p),
                detail: "online-E4-forward-dX-dW".into(),
            });
        }
        cs.push(Component {
            id: format!("numeric.optimizer792.step{step}"),
            statement: state
                .optimizer_statement(step - 1, local.clone())?
                .statement,
            kind: Kind::Graph,
            detail: "original-FP32-optimizer-private-LR-input".into(),
        });
    }
    Ok((cs, boundaries))
}

fn finish_components(
    run: &AcceptedRun,
    cs: Vec<Component>,
    boundaries: &boundary::BoundaryRecipe,
) -> Result<PreparedComponents, String> {
    if cs.iter().map(|c| &c.id).ne(required_ids().iter()) {
        return Err("private126 assembled order".into());
    }
    let coverage = coverage::check(run, &cs, boundaries)?;
    let mut numerical_constraint_parts = Vec::new();
    let mut at = 0;
    for c in &cs {
        let n = c.statement.plan.parts.len();
        let chosen = if matches!(c.kind, Kind::DerivedMachine | Kind::ConnectionsOnly) {
            (0..n).collect::<BTreeSet<_>>()
        } else {
            BTreeSet::from([0, n / 2, n - 1])
        };
        numerical_constraint_parts.extend(chosen.into_iter().map(|p| at + p));
        at += n;
    }
    let census=Value::Array(cs.iter().map(|c|json!({"component":c.id,"detail":c.detail,"family":match c.kind{Kind::Projection(_)=>"FP8-projection",Kind::Graph if c.id.contains("optimizer")=>"FP32-optimizer",Kind::Graph=>"native-model",Kind::DerivedMachine if c.id=="private-data.full"=>"private-data",Kind::DerivedMachine=>"private-state-or-batch",Kind::ConnectionsOnly=>"typed-storage-and-connections"},"source_words":c.statement.graph.input_len,"cells":c.statement.plan.nodes,"arithmetic_parts":c.statement.plan.parts.len(),"original_anchors":c.statement.anchors.len(),"original_allocations":c.statement.originals.len()})).collect());
    Ok(PreparedComponents {
        items: cs.into_iter().map(|c| (c.id, c.statement)).collect(),
        census,
        coverage,
        numerical_constraint_parts,
    })
}

/// Public fixed inventory and numerical statements. This returns no acceptance
/// flag. The admitted roots come only from immutable independent history.
pub fn components(
    run: &AcceptedRun,
    limits: streaming::Limits,
) -> Result<PreparedComponents, String> {
    let (cs, boundaries) = assemble_components(run, limits)?;
    finish_components(run, cs, &boundaries)
}

pub struct PreparedPrivateTrainingBundle {
    pub statement: Statement,
    pub required_components: Vec<String>,
    pub coverage: Value,
    pub component_census: Value,
    numerical_constraint_parts: Vec<usize>,
}
impl PreparedPrivateTrainingBundle {
    /// Compatibility numerical check: every required original anchor and raw
    /// packet, with only first/middle/last compiled FP32 packets per component.
    /// This is neither an exhaustive compiled-constraint check nor PCS proof.
    pub fn check_original_words(&self, words: &[Vec<u32>]) -> Result<Value, String> {
        self.check_original_words_inner(words, false, &mut |_, _| {})
    }

    /// Opt-in exhaustive numerical check over all compiled actual/control
    /// packets, including the aggregate ONE packet. All required anchors are
    /// compared first. Progress contains fixed public counts only. Raw messages
    /// are not authenticated to their PCS roots by this numerical-only method.
    pub fn check_original_words_all_packets(
        &self,
        words: &[Vec<u32>],
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Value, String> {
        self.check_original_words_inner(words, true, progress)
    }

    fn check_original_words_inner(
        &self,
        words: &[Vec<u32>],
        all_packets: bool,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Value, String> {
        let s = &self.statement;
        if words.len() != s.originals.len() {
            return Err("private complete numeric original census".into());
        }
        for (o, w) in s.originals.iter().zip(words) {
            if w.len() != 16384 || w.get(..o.prefix.len()) != Some(o.prefix.as_slice()) {
                return Err("private complete numeric original prefix".into());
            }
        }
        let mut inputs = vec![None; s.graph.input_len];
        for a in &s.anchors {
            if a.node < inputs.len() {
                let value = *words[a.origin]
                    .get(a.index)
                    .ok_or("private complete numeric source")?;
                if inputs[a.node].is_some_and(|old| old != value) {
                    return Err("private complete numeric source disagreement".into());
                }
                inputs[a.node] = Some(value);
            }
        }
        let input = inputs
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or("private complete numeric source anchor absent")?;
        let cells = s.evaluate_inputs(&input)?;
        for a in &s.anchors {
            if cells.get(a.node) != words[a.origin].get(a.index) {
                return Err("private complete numerical anchor mismatch".into());
            }
        }
        // Raw evaluators may need constraint checks to reject assignments.
        // Compatibility mode retains its existing selectors; exhaustive mode
        // additionally checks every FP32 packet and the final aggregate ONE.
        let parts = if all_packets {
            (0..s.plan.parts.len()).collect::<Vec<_>>()
        } else {
            self.numerical_constraint_parts.clone()
        };
        numerical::check_packets(
            &parts,
            |part, control| s.compile_packet(part, if control { &s.controls } else { &cells }),
            progress,
        )?;
        let mut result = json!({"schema":"tiny792-private126-numerical-check-v1","numerical_only":true,"components":self.required_components.len(),"original_allocations":s.originals.len(),"source_words":s.graph.input_len,"cells":s.plan.nodes,"arithmetic_parts":s.plan.parts.len(),"original_anchors":s.anchors.len(),"required_interfaces_closed":self.coverage["required_interfaces_closed"],"compiled_constraint_packets_checked":parts.len(),"raw_packets_checked":"all-required-raw-data-state-and-bridge-packets","FP32_constraint_packets_checked":"fixed-first-middle-last-per-numerical-component","different_words":0,"whole_training_verified":false,"cryptographic_proof_verified":false,"end_to_end_zero_knowledge_claim":false});
        if all_packets {
            result["constraint_check_mode"] = json!("all-compiled-packets-v1");
            result["FP32_constraint_packets_checked"] = json!("all-including-aggregate-ONE");
            result["actual_constraint_packets_checked"] = json!(parts.len());
            result["control_constraint_packets_checked"] = json!(parts.len());
            result["all_compiled_constraint_packets_checked"] = json!(true);
            result["original_messages_PCS_authenticated"] = json!(false);
            result["all_trace_verified"] = json!(false);
        }
        Ok(result)
    }
}

/// Root's dedicated private126 admission keeps legacy/generic caps unchanged.
/// Final acceptance belongs to the external Reader, never this factory.
pub fn build(
    run: &AcceptedRun,
    limits: streaming::Limits,
) -> Result<PreparedPrivateTrainingBundle, String> {
    if run.training_policy()
        != Some(&super::deepseek_private_registration::required_training_policy())
    {
        return Err(
            "private complete proof requires pre-registered complete-training policy".into(),
        );
    }
    let p = components(run, limits.clone())?;
    finish_bundle(run, p, limits)
}

fn finish_bundle(
    run: &AcceptedRun,
    p: PreparedComponents,
    limits: streaming::Limits,
) -> Result<PreparedPrivateTrainingBundle, String> {
    if p.coverage["required_interfaces_closed"] != true {
        return Err("private complete interfaces remain unresolved".into());
    }
    let ids = required_ids();
    let binding = json!({"schema":"tiny792-private126-required-bundle-v1","policy_sha256":sha(POLICY),"run_id":run.run_id(),"registration_digest":run.registration_digest(),"record_digests":run.record_digests(),"registered_training_policy":run.training_policy(),"required_components":ids,"required_interface_coverage":p.coverage,"component_census":p.census,"backward_policy":BACKWARD_POLICY,"given_W0":"registered-finite-FP32-W0-not-seed-to-W0","factory_issues_training_receipts":false,"all_trace_verified":false,"raw_code_and_i64_capture_bridge_verified":false,"end_to_end_zero_knowledge_claim":false});
    let statement =
        Statement::new_private_training_bundle_streaming(&ids, p.items, binding, limits)?;
    Ok(PreparedPrivateTrainingBundle {
        statement,
        required_components: ids,
        coverage: p.coverage,
        component_census: p.census,
        numerical_constraint_parts: p.numerical_constraint_parts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_private_inventory_is126_ordered_unique() {
        let ids = required_ids();
        assert_eq!(ids.len(), 126);
        assert_eq!(ids.iter().collect::<BTreeSet<_>>().len(), 126);
        assert_eq!(ids[13], "private-data.full");
        assert_eq!(ids[14], "private-batch.step1");
        assert_eq!(ids[15], "private-batch.step2");
        assert_eq!(ids[16], "numeric.native00.step1");
        assert_eq!(ids[70], "numeric.optimizer792.step1");
        assert_eq!(ids[125], "numeric.optimizer792.step2");
    }
    #[test]
    fn pruning_retains_every_noninput_constraint_even_off_output_path() {
        let mut g = Graph::new(4);
        g.operation(super::super::fp32_graph::Op::Sqrt, 2, None, None);
        let n = g.bf16_cast(1);
        g.outputs = vec![n, 3];
        let cell = |n| trace::Cell {
            semantic_id: format!("synthetic/{n}"),
            element: 0,
            trace_index: n,
        };
        let c = trace::Case {
            name: "synthetic-unused".into(),
            graph: g.clone(),
            inputs: (0..4).map(cell).collect(),
            claims: vec![
                trace::Claim {
                    node: n,
                    cell: cell(4),
                },
                trace::Claim {
                    node: 3,
                    cell: cell(5),
                },
            ],
        };
        let (p, k) = prune_native_sources(&c).unwrap();
        assert_eq!(k, vec![1, 2, 3]);
        assert_eq!(
            p.graph.nodes.len() - p.graph.input_len,
            g.nodes.len() - g.input_len + 1
        );
        assert!(p.graph.eval(&[0, (-1f32).to_bits(), 0]).is_err());
    }
}
