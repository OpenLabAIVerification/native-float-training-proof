//! Verifier-owned fixed REQUIRED numerical inventory for the pinned S8 run.
//!
//! This factory accepts independently approved registry digests, not a prover's
//! Graph, selector list, component list or acceptance flag. It assembles one
//! rolling original-allocation view forest. This factory and its numerical
//! helper issue no training acceptance. Only the independently pinned complete
//! stream verifier may issue a declared-relation receipt after every required
//! proof, original-root join, opening audit and physical EOF succeeds.
use super::{
    deepseek_native_s8::{boundary, trace},
    deepseek_trace_binding::{
        self as binding, Origin,
        coordinator::{
            self, Anchor, Statement, optimizer_bindings, projection_bindings, streaming,
        },
    },
    deepseek_trace_state_binding::{RegisteredStateBindings, RegistryAuthority},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
mod coverage;
mod coverage_state;
mod semantics;

pub const BACKWARD_POLICY: &str = "declared-native-custom-VJP-v1;STE-and-quantized-adjoints;not-the-mathematical-derivative-of-discrete-FP8-casts";
pub const POLICY: &[u8] = b"deepseek-S8-two-step-required-bundle-v1;independently-approved-registry-history;fixed119orderedcomponents;9state-94native-14projection-2optimizer;all-native-noninputnodes-retained;dead-source-slots-excluded;finite-self-equality-for-direct-only-sources;one-global-original-view-forest;all792given-finite-W0;seed-provenance-only;native-custom-VJP-STE-quantized-adjoints;required-source-and-sink-provenance;raw-code-i64-diagnostics-unclaimed;whole-training-receipt-only-after-independent-complete-stream-verification\0";
const STATE_IDS: [&str; 9] = [
    "state.rng.step1",
    "state.rng.step2",
    "state.public.step1",
    "state.public.step2",
    "state.private-copies.step1",
    "state.private-copies.step2",
    "state.storage.step1",
    "state.storage.step2",
    "state.initial-moments-zero",
];

/// Public authority-fixed order; there is no API accepting an alternative list.
pub fn required_ids() -> Vec<String> {
    let mut ids = STATE_IDS.map(str::to_owned).to_vec();
    for step in 1..=2 {
        for case in 0..47 {
            ids.push(format!("numeric.native{case:02}.step{step}"));
        }
        for projection in 0..7 {
            ids.push(format!("numeric.projection{projection}.step{step}"));
        }
        ids.push(format!("numeric.optimizer792.step{step}"));
    }
    ids
}

pub struct PreparedTrainingBundle {
    pub statement: Statement,
    pub required_components: Vec<String>,
    /// Public structural provenance only. It contains no witness values.
    pub coverage: Value,
}
impl PreparedTrainingBundle {
    /// Checking words evaluates the declared relation and original equality
    /// obligations only. It neither opens PCS roots nor verifies any proof.
    pub fn check_original_words(&self, original_words: &[Vec<u32>]) -> Result<Value, String> {
        let s = &self.statement;
        if original_words.len() != s.originals.len() {
            return Err("whole numeric original allocation inventory".into());
        }
        for (origin, words) in s.originals.iter().zip(original_words) {
            if words.get(..origin.prefix.len()) != Some(origin.prefix.as_slice()) {
                return Err("whole numeric original prefix mismatch".into());
            }
        }
        let mut input = vec![None; s.graph.input_len];
        for anchor in &s.anchors {
            let words = original_words
                .get(anchor.origin)
                .ok_or("whole numeric original index")?;
            let actual = *words
                .get(anchor.index)
                .ok_or("whole numeric original cell")?;
            if anchor.node < input.len() {
                if input[anchor.node]
                    .replace(actual)
                    .is_some_and(|old| old != actual)
                {
                    return Err("whole numeric shared source disagreement".into());
                }
            }
        }
        let input = input
            .into_iter()
            .map(|v| v.ok_or("whole numeric missing source anchor".to_owned()))
            .collect::<Result<Vec<_>, _>>()?;
        let values = s.evaluate_inputs(&input)?;
        for anchor in &s.anchors {
            if values.get(anchor.node) != original_words[anchor.origin].get(anchor.index) {
                return Err(format!("whole numerical anchor mismatch: {}", anchor.id));
            }
        }
        Ok(
            json!({"schema":"deepseek-required-bundle-numerical-check-v1","numerical_only":true,
            "required_components":self.required_components.len(),"original_allocations":s.originals.len(),
            "source_words":s.graph.input_len,"cells":s.plan.nodes,"packets":s.plan.parts.len(),
            "original_anchors":s.anchors.len(),"different_words":0,"whole_training_verified":false,
            "full_step_verified":false,"cryptographic_proof_verified":false}),
        )
    }
}
fn typed_digest(v: &Value) -> Result<String, String> {
    let mut h = Sha256::new();
    h.update(b"DEEPSEEK-CPU-CANONICAL-v1\0");
    h.update(binding::canonical(v)?);
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}
fn step_context(state: &RegisteredStateBindings, step: usize) -> Result<Value, String> {
    let record = &state.records()[step - 1];
    let trace = &record["trace_commitment"];
    Ok(
        json!({"profile_id":binding::PROFILE,"run_id":state.registration()["run_id"],"step":step,
        "registration_digest":typed_digest(state.registration())?,"record_digest":typed_digest(record)?,
        "trace_header_sha256":trace["header_sha256"],"trace_layout_sha256":trace["layout_sha256"]}),
    )
}
fn pages(record: &Value) -> Result<Value, String> {
    Ok(Value::Array(record["trace_commitment"]["pages"].as_array().ok_or("whole trace pages")?.iter().map(|p|
        json!({"page_index":p["index"],"logical_offset":p["offset"],"count":p["count"],"descriptor":p["native"]})).collect()))
}
fn incoming<'a>(state: &'a RegisteredStateBindings, step: usize) -> &'a Value {
    if step == 1 {
        &state.registration()["private_commitments"]
    } else {
        &state.records()[0]["outgoing_private"]
    }
}
fn expected_projection(
    state: &RegisteredStateBindings,
    step: usize,
    projection: usize,
) -> Result<Value, String> {
    Ok(
        json!({"schema":"deepseek-original-projection-stream-expected-v1","packet_kind":projection_bindings::PACKET_KIND,
        "binding":step_context(state,step)?,"layout":state.layout(),"trace_pages":pages(&state.records()[step-1])?,
        "masters_root":incoming(state,step)["masters"],"projection":projection}),
    )
}
fn expected_optimizer(state: &RegisteredStateBindings, step: usize) -> Result<Value, String> {
    let objects = |v: &Value| json!({"masters":v["masters"],"m":v["m"],"v":v["v"]});
    Ok(
        json!({"schema":"deepseek-original-optimizer-stream-expected-v1","packet_kind":optimizer_bindings::PACKET_KIND,
        "binding":step_context(state,step)?,"layout":state.layout(),"trace_pages":pages(&state.records()[step-1])?,
        "incoming_private":objects(incoming(state,step)),"outgoing_private":objects(&state.records()[step-1]["outgoing_private"]),
        "completed_steps":step-1,"learning_rate_bits":0.0006f32.to_bits(),
        "decay_mask":(0..792).map(|i|i<640||i>=728).collect::<Vec<_>>()}),
    )
}
/// Remove ONLY unused source slots. Every noninput node, including assertions
/// and domain checks outside the output ancestry, is retained in original order.
fn prune_native_sources(case: &trace::Case) -> Result<(trace::Case, Vec<usize>), String> {
    let graph = &case.graph;
    graph
        .validate()
        .map_err(|_| "native source-pruning approved graph")?;
    if case.inputs.len() != graph.input_len
        || graph.outputs != case.claims.iter().map(|c| c.node).collect::<Vec<_>>()
    {
        return Err("native source-pruning exact Case inventory".into());
    }
    let mut used = vec![false; graph.input_len];
    for node in &graph.nodes[graph.input_len..] {
        for dependency in node.dependencies() {
            if dependency < used.len() {
                used[dependency] = true;
            }
        }
    }
    let used_by_noninput = used.clone();
    for &output in &graph.outputs {
        if output < used.len() {
            used[output] = true;
        }
    }
    let kept = (0..used.len()).filter(|&i| used[i]).collect::<Vec<_>>();
    let mut next = super::fp32_graph::Graph::new(kept.len());
    let mut map = vec![usize::MAX; graph.nodes.len()];
    for (n, &old) in kept.iter().enumerate() {
        map[old] = n;
    }
    for old in graph.input_len..graph.nodes.len() {
        map[old] = next
            .append_node_remapped(graph.nodes[old], &map)
            .map_err(|_| "native source-pruning topology")?;
    }
    // A raw direct output is still a finite-FP32 source. Make it an
    // arithmetic packet source without changing its word, sign or FTZ policy.
    // allocate_word proves its32-bit reconstruction AND finite exponent.
    for &old in &kept {
        if !used_by_noninput[old] {
            next.assert_equal(map[old], map[old]);
        }
    }
    next.outputs = graph.outputs.iter().map(|&i| map[i]).collect();
    let mut pruned = case.clone();
    pruned.graph = next;
    pruned.inputs = kept.iter().map(|&i| case.inputs[i].clone()).collect();
    for claim in &mut pruned.claims {
        claim.node = map[claim.node];
    }
    Ok((pruned, kept))
}
fn native_statement(
    state: &RegisteredStateBindings,
    step: usize,
    case: &trace::Case,
    limits: streaming::Limits,
) -> Result<Statement, String> {
    let source_graph_sha256 = case
        .graph
        .digest()
        .map_err(|_| "native source graph digest")?
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let (case, kept_source_indices) = prune_native_sources(case)?;
    let controls = case.public_control_inputs();
    case.graph
        .eval(&controls)
        .map_err(|_| "individual native public control admission")?;
    let (entries, total) = binding::entries(state.layout())?;
    let by_id = state.layout()["entries"]
        .as_array()
        .unwrap()
        .iter()
        .zip(entries)
        .map(|(v, e)| (v["semantic_id"].as_str().unwrap().to_owned(), e))
        .collect::<BTreeMap<_, _>>();
    let verify_cell = |c: &trace::Cell| -> Result<(), String> {
        let e = by_id
            .get(&c.semantic_id)
            .ok_or("whole native Cell semantic ID")?;
        if c.element >= e.count || c.trace_index != e.offset + c.element {
            return Err("whole native Cell map".into());
        }
        Ok(())
    };
    let context = step_context(state, step)?;
    let originals = state.records()[step - 1]["trace_commitment"]["pages"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(p, v)| {
            let offset = p * binding::PAGE_DATA;
            let count = binding::PAGE_DATA.min(total - offset);
            Ok(Origin {
                root: binding::parse_root(&v["native"])?,
                prefix: binding::prefix(
                    p,
                    offset,
                    count,
                    total,
                    context["trace_header_sha256"].as_str().unwrap(),
                    context["trace_layout_sha256"].as_str().unwrap(),
                )?,
                label: format!("step{step}-original-trace-{p}"),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut anchors = Vec::new();
    let mut add = |id: String, node: usize, c: &trace::Cell| -> Result<(), String> {
        verify_cell(c)?;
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
    Statement::new_streaming(
        &case.graph,
        originals,
        anchors,
        &controls,
        json!({"schema":"deepseek-whole-native-case-binding-v1","policy_sha256":binding::sha(POLICY),
            "backward_policy":BACKWARD_POLICY,"step_context":context,"case_name":case.name,"source_graph_sha256":source_graph_sha256,"kept_source_indices":kept_source_indices,"selector_payload":case.selector_payload()}),
        limits,
    )
}
/// Sole whole factory. `authority` is constructed from the independent notary's
/// accepted digests; passing hashes computed from a producer's proposed history
/// would violate this API's authority premise. No component payload is accepted.
pub fn build(
    authority: &RegistryAuthority,
    registration: &Value,
    records: &[Value],
    limits: streaming::Limits,
) -> Result<PreparedTrainingBundle, String> {
    let state = RegisteredStateBindings::from_expected(authority, registration, records)?;
    semantics::validate(&state.registration()["objects"]["recipe"]["profile"])?;
    if state.registration()["objects"]["recipe"]["profile"]["data"]["dataset_root"]
        != state.registration()["roots"]["dataset"]
    {
        return Err("whole recipe/data authority mismatch".into());
    }
    let ids = required_ids();
    if state.required_ids() != ids[..9] {
        return Err("whole factory exact state rule order".into());
    }
    // Each child retains the historical1TiB budget. Only the explicit fixed119
    // global assembly may select the new2TiB aggregate profile.
    let local_limits = streaming::Limits {
        max_total_bytes: limits.max_total_bytes.min(1u64 << 40),
        max_events: limits.max_events,
    };
    let mut components = Vec::with_capacity(ids.len());
    for id in &ids[..9] {
        components.push((
            id.clone(),
            state
                .statement(id, local_limits.clone())
                .map_err(|e| format!("{id}: {e}"))?,
        ));
    }
    let mut cases = trace::composition_cases(state.layout())?;
    if cases.len() != 44 {
        return Err("whole fixed native44 inventory".into());
    }
    let boundaries = boundary::recipe(state.layout())?;
    if boundaries.cases.len() != 3 {
        return Err("whole fixed boundary3 inventory".into());
    }
    cases.extend(boundaries.cases.iter().cloned());
    let mut coverage = coverage::Coverage::new(&state, &components, &boundaries)?;
    let mut component_census = Vec::new();
    for step in 1..=2 {
        for (ordinal, case) in cases.iter().enumerate() {
            let id = format!("numeric.native{ordinal:02}.step{step}");
            let native = native_statement(&state, step, case, local_limits.clone())
                .map_err(|e| format!("{id}({}): {e}", case.name))?;
            component_census.push(json!({"component":id,"case_name":case.name,"cells":native.plan.nodes,"anchors":native.anchors.len(),"packets":native.plan.parts.len()}));
            components.push((id, native));
        }
        coverage.native(step, &cases)?;
        let mut projections = Vec::new();
        for p in 0..7 {
            let b = projection_bindings::from_expected(
                &expected_projection(&state, step, p)?,
                local_limits.clone(),
            )
            .map_err(|e| format!("numeric.projection{p}.step{step}: {e}"))?;
            component_census.push(json!({"component":format!("numeric.projection{p}.step{step}"),"cells":b.statement.plan.nodes,"anchors":b.statement.anchors.len(),"packets":b.statement.plan.parts.len()}));
            projections.push(b.statement.clone());
            components.push((format!("numeric.projection{p}.step{step}"), b.statement));
        }
        let opt = optimizer_bindings::from_expected(
            &expected_optimizer(&state, step)?,
            local_limits.clone(),
        )
        .map_err(|e| format!("numeric.optimizer792.step{step}: {e}"))?
        .statement;
        component_census.push(json!({"component":format!("numeric.optimizer792.step{step}"),"cells":opt.plan.nodes,"anchors":opt.anchors.len(),"packets":opt.plan.parts.len()}));
        coverage.numeric(step, &projections, &opt)?;
        components.push((format!("numeric.optimizer792.step{step}"), opt));
    }
    let report = coverage.finish(&cases, &boundaries)?;
    let total_cells = components
        .iter()
        .map(|(_, s)| s.graph.nodes.len())
        .sum::<usize>();
    if total_cells >= super::fp32_graph::MAX_GRAPH_NODES {
        return Err(format!(
            "whole canonical bundle cell admission: observed={total_cells} cap={} (source deduplication required; no cap relaxation)",
            super::fp32_graph::MAX_GRAPH_NODES
        ));
    }
    let binding = json!({"schema":"deepseek-required-two-step-bundle-binding-v1","policy_sha256":binding::sha(POLICY),
        "profile_id":binding::PROFILE,"backward_policy":BACKWARD_POLICY,"numerical_policy_sha256":semantics::digest()?,"registration_digest":typed_digest(registration)?,
        "record_digests":[typed_digest(&records[0])?,typed_digest(&records[1])?],"required_components":ids,
        "required_interface_coverage":report,"component_census":component_census,
        "master_initialization":"registered-finite-FP32-W0-given;seed-provenance-only",
        "all_trace_verified":false,"raw_code_and_i64_capture_bridge_verified":false,
        "factory_issues_training_receipts":false});
    let statement = Statement::new_training_bundle_streaming(&ids, components, binding, limits)?;
    Ok(PreparedTrainingBundle {
        statement,
        required_components: ids,
        coverage: report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_pruning_preserves_nonoutput_constraints_and_claims() {
        use super::super::fp32_graph::{Graph, Op};
        let mut graph = Graph::new(4);
        let hidden = graph.operation(Op::Sqrt, 2, None, None);
        let output = graph.bf16_cast(1);
        graph.outputs = vec![output, 3];
        let cell = |n| trace::Cell {
            semantic_id: format!("SYNTHETIC/{n}"),
            element: 0,
            trace_index: n,
        };
        let case = trace::Case {
            name: "SYNTHETIC-unused-source".into(),
            graph: graph.clone(),
            inputs: (0..4).map(cell).collect(),
            claims: vec![
                trace::Claim {
                    node: output,
                    cell: cell(4),
                },
                trace::Claim {
                    node: 3,
                    cell: cell(5),
                },
            ],
        };
        let (pruned, kept) = prune_native_sources(&case).unwrap();
        assert_eq!(kept, vec![1, 2, 3]);
        assert_eq!(
            pruned.graph.nodes.len() - pruned.graph.input_len,
            graph.nodes.len() - graph.input_len + 1
        );
        assert_eq!(pruned.inputs[1].trace_index, 2);
        assert_eq!(pruned.claims[1].node, 2);
        assert!(pruned.graph.eval(&[0, (-1f32).to_bits(), 0]).is_err());
        assert!(hidden >= graph.input_len);
        assert!(pruned.graph.eval(&[0, 1f32.to_bits(), 0]).is_ok());
    }
    #[test]
    fn direct_output_alias_has_genuine_source_admission_without_rounding() {
        use super::super::fp32_graph::Graph;
        use crate::{adamw_native_private_pcs::Root, hash_pcs::LigeroCommitment};
        let mut graph = Graph::new(1);
        graph.outputs = vec![0];
        let cell = trace::Cell {
            semantic_id: "SYNTHETIC/direct-word".into(),
            element: 0,
            trace_index: 0,
        };
        let case = trace::Case {
            name: "SYNTHETIC/direct-output".into(),
            graph,
            inputs: vec![cell.clone()],
            claims: vec![trace::Claim { node: 0, cell }],
        };
        let (pruned, kept) = prune_native_sources(&case).unwrap();
        assert_eq!(kept, vec![0]);
        let s = Statement::new_streaming(
            &pruned.graph,
            vec![Origin {
                root: Root {
                    variables: 15,
                    commitment: LigeroCommitment::with_hiding([7; 32], true),
                },
                prefix: Vec::new(),
                label: "SYNTHETIC-not-proof-valid".into(),
            }],
            vec![Anchor {
                id: "same-original-input-and-output".into(),
                node: 0,
                origin: 0,
                index: 0,
            }],
            &[0],
            json!({"SYNTHETIC":true}),
            streaming::Limits {
                max_total_bytes: 1 << 30,
                max_events: 64,
            },
        )
        .unwrap();
        assert!(s.plan.parts.iter().any(|p| p.sources.contains(&0)));
        for word in [0u32, 0x80000000, 1, 0x80000001, 0x007fffff] {
            assert_eq!(s.evaluate_inputs(&[word]).unwrap()[0], word);
        }
        assert!(s.evaluate_inputs(&[0x7f800000]).is_err());
        assert!(s.evaluate_inputs(&[0x7fc00000]).is_err());
    }
    #[test]
    fn fixed_order_is_complete_and_unique() {
        let ids = required_ids();
        assert_eq!(ids.len(), 119);
        assert_eq!(ids[..9], STATE_IDS.map(str::to_owned));
        assert_eq!(ids[9], "numeric.native00.step1");
        assert_eq!(ids[63], "numeric.optimizer792.step1");
        assert_eq!(ids[64], "numeric.native00.step2");
        assert_eq!(ids[118], "numeric.optimizer792.step2");
        assert_eq!(ids.iter().collect::<BTreeSet<_>>().len(), 119);
    }
    #[test]
    fn unapproved_registry_cannot_select_components() {
        let a = RegistryAuthority::from_independently_approved_digests(
            "1".repeat(64),
            ["2".repeat(64), "3".repeat(64)],
            "4".repeat(64),
            "5".repeat(64),
        )
        .unwrap();
        let limits = streaming::Limits {
            max_total_bytes: 1 << 30,
            max_events: 10000,
        };
        assert!(build(&a, &json!({"components":required_ids()}), &[], limits).is_err());
    }
}
