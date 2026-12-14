//! Value-independent source-to-sink provenance. Equality links connect copies;
//! only approved numerical functions create new computationally known values.
//! In particular neither a type guard nor a committed outgoing checkpoint is
//! treated as a computational producer.
use super::*;
use crate::private_training::deepseek_trace_binding::projection::{ProjectionPlan, Relation};
type Key = ([u8; 32], usize);
type Pair = (Key, Key);
fn key(g: &GivenRoot, index: usize) -> Key {
    (g.root.commitment.root, 24 + index)
}
fn trace_key(run: &AcceptedRun, step: usize, index: usize) -> Result<Key, String> {
    let p = run
        .traces()
        .get(step - 1)
        .and_then(|ps| ps.get(index / binding::PAGE_DATA))
        .ok_or("private coverage trace page")?;
    if index >= 152646 {
        return Err("private coverage trace index".into());
    }
    Ok(key(p, index % binding::PAGE_DATA))
}
fn cell_key(run: &AcceptedRun, step: usize, c: &trace::Cell) -> Result<Key, String> {
    let entries = run.trace_layout()["entries"]
        .as_array()
        .ok_or("private coverage trace entries")?;
    let e = entries
        .iter()
        .find(|e| e["semantic_id"] == c.semantic_id)
        .ok_or("private coverage Cell semantic ID")?;
    let n = binding::number(&e["count"])?;
    let offset = binding::number(&e["offset"])?;
    if c.element >= n || c.trace_index != offset + c.element {
        return Err("private coverage Cell bounds".into());
    }
    trace_key(run, step, c.trace_index)
}
fn akey(s: &Statement, a: &Anchor) -> Result<Key, String> {
    let o = s
        .originals
        .get(a.origin)
        .ok_or("private coverage original")?;
    if a.index >= 16384 {
        return Err("private coverage original cell bounds".into());
    }
    Ok((o.root.commitment.root, a.index))
}
fn pair(a: Key, b: Key) -> Pair {
    if a <= b { (a, b) } else { (b, a) }
}
fn equalities(cs: &[Component]) -> Result<BTreeSet<Pair>, String> {
    let mut out = BTreeSet::new();
    for c in cs {
        let mut groups = BTreeMap::<usize, BTreeSet<Key>>::new();
        for a in &c.statement.anchors {
            groups
                .entry(a.node)
                .or_default()
                .insert(akey(&c.statement, a)?);
        }
        for group in groups.values() {
            let keys = group.iter().copied().collect::<Vec<_>>();
            for (i, &a) in keys.iter().enumerate() {
                for &b in &keys[i + 1..] {
                    out.insert(pair(a, b));
                }
            }
        }
    }
    Ok(out)
}
fn external(
    run: &AcceptedRun,
    step: usize,
    b: &boundary::OriginalBinding,
    out: bool,
) -> Result<Key, String> {
    use boundary::OriginalObject as O;
    if b.object == O::PublicBatchTokens {
        if out {
            return Err("private coverage outgoing token role".into());
        }
        return Ok(key(&run.batches()[step - 1], 3 + b.original_element));
    }
    let role = match b.object {
        O::Masters => "masters",
        O::MomentM => "m",
        O::MomentV => "v",
        O::Counters => "counters",
        O::LearningRate => "lr",
        O::Rng => "rng",
        O::PublicBatchTokens => unreachable!(),
    };
    let n = super::super::deepseek_private_registration::role_words(role)?;
    if b.original_element >= n {
        return Err("private coverage original role width".into());
    }
    let snapshot = if out { step } else { step - 1 };
    let g = run.snapshots()[snapshot]
        .get(role)
        .ok_or("private coverage state role")?;
    Ok(key(g, b.original_element))
}
fn graph_nodes(graph: &Graph, initial: &[bool]) -> Result<Vec<bool>, String> {
    if graph.nodes.len() != initial.len() {
        return Err("private provenance Graph shape".into());
    }
    let mut known = initial.to_vec();
    for (n, node) in graph.nodes.iter().enumerate() {
        if !matches!(node, Node::Input { .. }) {
            let ds = node.dependencies();
            if ds.iter().any(|&i| i >= n) {
                return Err("private provenance Graph topology".into());
            }
            known[n] |= ds.iter().all(|&i| known[i]);
        }
    }
    Ok(known)
}
fn propagate(c: &Component, known: &mut BTreeSet<Key>) -> Result<(), String> {
    let s = &c.statement;
    let mut cells = vec![false; s.plan.nodes];
    for a in &s.anchors {
        if known.contains(&akey(s, a)?) {
            cells[a.node] = true;
        }
    }
    match c.kind {
        Kind::ConnectionsOnly => (),
        Kind::DerivedMachine => {
            if cells[..s.graph.input_len].iter().all(|&v| v) {
                cells[s.graph.input_len..].fill(true);
            }
        }
        Kind::Graph => {
            cells = graph_nodes(&s.graph, &cells)?;
        }
        Kind::Projection(p) => {
            let plan = ProjectionPlan::for_projection(p)?;
            if s.graph.input_len != plan.source_words || cells.len() != plan.cells + 1 {
                return Err("private provenance hybrid shape".into());
            }
            cells[plan.cells] = true;
            for stage in &plan.stages {
                match &stage.relation {
                    Relation::Graph { graph, .. } => {
                        let mut inner = vec![false; graph.nodes.len()];
                        for (i, &n) in stage.inputs.iter().enumerate() {
                            inner[i] = cells[n];
                        }
                        for (n, &cell) in stage.node_cells.iter().enumerate() {
                            inner[n] |= cells[cell];
                        }
                        let inner = graph_nodes(graph, &inner)?;
                        for (n, &cell) in stage.node_cells.iter().enumerate() {
                            cells[cell] |= inner[n];
                        }
                    }
                    Relation::Dot { .. } => {
                        if stage.inputs.iter().all(|&i| cells[i]) {
                            for &n in &stage.outputs {
                                cells[n] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    for a in &s.anchors {
        if cells[a.node] {
            known.insert(akey(s, a)?);
        }
    }
    Ok(())
}
fn initial(run: &AcceptedRun) -> Result<BTreeSet<Key>, String> {
    let mut known = BTreeSet::new();
    for (g, n) in [(run.recipe(), 64), (run.dataset(), 8203)] {
        for i in 0..n {
            known.insert(key(g, i));
        }
    }
    for role in ["masters", "m", "v", "counters", "lr", "rng", "loader"] {
        let g = run.snapshots()[0]
            .get(role)
            .ok_or("private primary state role")?;
        for i in 0..super::super::deepseek_private_registration::role_words(role)? {
            known.insert(key(g, i));
        }
    }
    Ok(known)
}
pub(super) fn check(
    run: &AcceptedRun,
    cs: &[Component],
    boundary: &boundary::BoundaryRecipe,
) -> Result<Value, String> {
    if cs.iter().map(|c| &c.id).ne(required_ids().iter()) {
        return Err("private provenance immutable component inventory".into());
    }
    let joins = equalities(cs)?;
    let mut obligations = 0;
    for step in 1..=2 {
        for (out, bs) in [
            (false, &boundary.original_sources),
            (true, &boundary.outgoing_state),
        ] {
            for b in bs {
                let a = external(run, step, b, out)?;
                let t = cell_key(run, step, &b.cell)?;
                if !joins.contains(&pair(a, t)) {
                    return Err(format!(
                        "private original source/sink lacks SAME-node equality: step{step}/{}",
                        b.object.label()
                    ));
                }
                obligations += 1;
            }
        }
    }
    let mut known = initial(run)?;
    let primary = known.len();
    let mut passes = 0;
    loop {
        let before = known.len();
        for c in cs {
            propagate(c, &mut known)?;
        }
        passes += 1;
        if before == known.len() {
            break;
        }
        if passes > 2 * 152646 + 10000 {
            return Err("private provenance fixed-point bound".into());
        }
    }
    let mut required = BTreeSet::<Key>::new();
    let mut roles = Vec::new();
    for snapshot in 1..=2 {
        for role in ["masters", "m", "v", "counters", "lr", "rng", "loader"] {
            let g = run.snapshots()[snapshot]
                .get(role)
                .ok_or("private coverage outgoing role")?;
            let n = super::super::deepseek_private_registration::role_words(role)?;
            let count = (0..n).filter(|&i| !known.contains(&key(g, i))).count();
            roles.push(json!({"snapshot":snapshot,"role":role,"words":n,"unresolved":count}));
            for i in 0..n {
                required.insert(key(g, i));
            }
        }
    }
    for step in 1..=2 {
        for b in &boundary.original_sources {
            required.insert(cell_key(run, step, &b.cell)?);
        }
        for c in &boundary.required_sinks {
            required.insert(cell_key(run, step, c)?);
        }
        for i in 0..27 {
            required.insert(key(&run.batches()[step - 1], i));
        }
    }
    for c in cs {
        if matches!(c.kind, Kind::Projection(_)) || c.id.starts_with("numeric.optimizer") {
            for a in &c.statement.anchors {
                if a.node < c.statement.graph.input_len {
                    required.insert(akey(&c.statement, a)?);
                }
            }
        }
    }
    let missing = required
        .difference(&known)
        .copied()
        .collect::<BTreeSet<_>>();
    let mut frontier = Vec::new();
    for step in 1..=2 {
        for e in run.trace_layout()["entries"]
            .as_array()
            .ok_or("private coverage trace inventory")?
        {
            let start = binding::number(&e["offset"])?;
            let count = binding::number(&e["count"])?;
            let unresolved = (start..start + count)
                .filter(|&i| trace_key(run, step, i).is_ok_and(|k| missing.contains(&k)))
                .count();
            if unresolved > 0 {
                frontier.push(json!({"step":step,"semantic_id":e["semantic_id"],"role":e["role"],"unresolved_words":unresolved}));
            }
        }
    }
    Ok(
        json!({"schema":"tiny792-private126-value-independent-coverage-v1","policy_sha256":sha(POLICY),"metadata_only":true,"value_independent":true,"required_components":cs.len(),"original_boundary_obligations":obligations,"primary_input_words":primary,"symbolically_known_original_cells":known.len(),"required_interface_cells":required.len(),"unresolved_required_cells":missing.len(),"fixed_point_passes":passes,"required_interfaces_closed":missing.is_empty(),"outgoing_roles":roles,"unresolved_frontier":frontier,"storage_guards_are_computational_producers":false,"outgoing_state_is_an_exogenous_input":false,"all_trace_verified":false,"whole_training_verified":false,"end_to_end_zero_knowledge_claim":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn graph_provenance_needs_all_operands() {
        let mut g = Graph::new(2);
        let n = g.assert_equal(0, 1);
        g.outputs = vec![n];
        assert!(!graph_nodes(&g, &[true, false, false]).unwrap()[n]);
        assert!(graph_nodes(&g, &[true, true, false]).unwrap()[n]);
    }
    #[test]
    fn constants_are_producers_without_unknown_private_inputs() {
        let mut g = Graph::new(1);
        let n = g.constant(1);
        g.outputs = vec![n];
        let k = graph_nodes(&g, &[false, false]).unwrap();
        assert!(!k[0]);
        assert!(k[n]);
    }
    #[test]
    fn positive_zero_storage_guard_does_not_create_source_provenance() {
        use crate::private_training::deepseek_private_state::machine::{StateMachine, StorageKind};
        use crate::{adamw_native_private_pcs::Root, hash_pcs::LigeroCommitment};
        use std::sync::Arc;
        let o = Origin {
            root: Root {
                variables: 15,
                commitment: LigeroCommitment::with_hiding([9; 32], true),
            },
            prefix: vec![0; 24],
            label: "synthetic-not-a-proof".into(),
        };
        let s = Statement::new_machine_streaming(
            Arc::new(StateMachine::storage(vec![StorageKind::PositiveZero]).unwrap()),
            vec![o],
            vec![Anchor {
                id: "synthetic-source".into(),
                node: 0,
                origin: 0,
                index: 24,
            }],
            json!({"synthetic":true}),
            streaming::Limits {
                max_total_bytes: 1 << 30,
                max_events: 128,
            },
        )
        .unwrap();
        let c = Component {
            id: "synthetic-storage".into(),
            statement: s,
            kind: Kind::ConnectionsOnly,
            detail: "synthetic".into(),
        };
        let mut known = BTreeSet::new();
        propagate(&c, &mut known).unwrap();
        assert!(known.is_empty());
        known.insert(([9; 32], 24));
        propagate(&c, &mut known).unwrap();
        assert_eq!(known.len(), 1);
    }
}

#[cfg(test)]
mod assembly_regressions;
