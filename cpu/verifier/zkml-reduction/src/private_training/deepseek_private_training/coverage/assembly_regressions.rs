//! The full verifier-owned126-component assembly, using synthetic public root
//! labels and the approved public trace geometry. No private training values,
//! cryptographic proof, or proof-acceptance fixture is used by these tests.
use super::*;
use crate::private_training::deepseek_private_training as factory;
use crate::private_training::{
    deepseek_private_registration::test_support::synthetic_accepted_training_run,
    deepseek_private_state::machine::{StateMachine, StorageKind},
};
use std::sync::{Arc, OnceLock};

struct Fixture {
    run: AcceptedRun,
    components: Vec<Component>,
    boundaries: boundary::BoundaryRecipe,
}

fn limits() -> streaming::Limits {
    streaming::Limits {
        max_total_bytes: 1 << 41,
        max_events: 1 << 20,
    }
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let run = synthetic_accepted_training_run();
        let (components, boundaries) = factory::assemble_components(&run, limits()).unwrap();
        assert_eq!(components.len(), COMPONENTS);
        Fixture {
            run,
            components,
            boundaries,
        }
    })
}

fn finish(cs: Vec<Component>) -> Result<PreparedPrivateTrainingBundle, String> {
    let f = fixture();
    let p = factory::finish_components(&f.run, cs, &f.boundaries)?;
    factory::finish_bundle(&f.run, p, limits())
}

/// Replace the numerical computation with raw storage guards, preserving every
/// original equality group. Its former outputs are now free committed inputs.
/// Inventory and same-node joins remain intact; provenance must reject it.
fn remove_computational_producer(cs: &mut [Component], id: &str) {
    let c = cs.iter_mut().find(|c| c.id == id).unwrap();
    assert!(matches!(c.kind, Kind::Graph));
    let mut mapped = BTreeMap::new();
    for a in &c.statement.anchors {
        let next = mapped.len();
        mapped.entry(a.node).or_insert(next);
    }
    let anchors = c
        .statement
        .anchors
        .iter()
        .cloned()
        .map(|mut a| {
            a.node = mapped[&a.node];
            a
        })
        .collect();
    c.statement = Statement::new_machine_streaming(
        Arc::new(StateMachine::storage(vec![StorageKind::Raw32; mapped.len()]).unwrap()),
        c.statement.originals.clone(),
        anchors,
        c.statement.binding.clone(),
        // Individual children retain the production1TiB admission ceiling;
        // only the dedicated complete bundle has the larger2TiB allowance.
        streaming::Limits {
            max_total_bytes: 1 << 40,
            max_events: 1 << 20,
        },
    )
    .unwrap();
    c.kind = Kind::ConnectionsOnly;
}

/// Remove only the externally authenticated end of one required same-node
/// state/trace equality, including any duplicate owner of that exact join.
fn remove_join(cs: &mut [Component], a: Key, t: Key) -> usize {
    let mut removed = 0;
    for c in cs {
        let mut groups = BTreeMap::<usize, BTreeSet<Key>>::new();
        for anchor in &c.statement.anchors {
            groups
                .entry(anchor.node)
                .or_default()
                .insert(akey(&c.statement, anchor).unwrap());
        }
        let nodes = groups
            .iter()
            .filter_map(|(&node, group)| (group.contains(&a) && group.contains(&t)).then_some(node))
            .collect::<BTreeSet<_>>();
        let kept = c
            .statement
            .anchors
            .iter()
            .filter(|anchor| {
                let drop = nodes.contains(&anchor.node) && akey(&c.statement, anchor).unwrap() == a;
                removed += usize::from(drop);
                !drop
            })
            .cloned()
            .collect();
        c.statement.anchors = kept;
    }
    removed
}

#[test]
fn accepted_private126_metadata_builds_with_complete_computational_coverage() {
    let f = fixture();
    // Exercise the public production entry point, including policy admission,
    // actual component construction, coverage and final aggregate admission.
    let p = factory::build(&f.run, limits()).unwrap();
    assert_eq!(p.required_components, required_ids());
    assert_eq!(p.coverage["required_interfaces_closed"], true);
    assert_eq!(p.coverage["unresolved_required_cells"], 0);
    assert_eq!(p.coverage["outgoing_state_is_an_exogenous_input"], false);
    assert_eq!(
        p.coverage["storage_guards_are_computational_producers"],
        false
    );
    assert_eq!(p.coverage["whole_training_verified"], false);
    assert!(
        p.coverage["outgoing_roles"]
            .as_array()
            .unwrap()
            .iter()
            .all(|role| role["unresolved"] == 0)
    );
}

#[test]
fn missing_optimizer_producer_cannot_be_replaced_by_outgoing_storage_inputs() {
    let f = fixture();
    let mut cs = f.components.clone();
    let joins = equalities(&cs).unwrap();
    remove_computational_producer(&mut cs, "numeric.optimizer792.step2");
    assert_eq!(equalities(&cs).unwrap(), joins);
    assert!(cs.iter().map(|c| &c.id).eq(required_ids().iter()));
    let prepared = factory::finish_components(&f.run, cs, &f.boundaries).unwrap();
    let c = prepared.coverage.clone();
    // Assert the actual caller rejection first: bypassing coverage must reach
    // acceptance and fail here, rather than only fail a report-shape assertion.
    let error = factory::finish_bundle(&f.run, prepared, limits())
        .err()
        .expect("missing computation was accepted");
    assert_eq!(error, "private complete interfaces remain unresolved");
    assert_eq!(c["required_interfaces_closed"], false);
    assert!(c["unresolved_required_cells"].as_u64().unwrap() > 0);
    assert!(
        c["outgoing_roles"]
            .as_array()
            .unwrap()
            .iter()
            .any(|role| role["snapshot"] == 2
                && role["role"] == "masters"
                && role["unresolved"].as_u64().unwrap() > 0)
    );
}

#[test]
fn missing_authenticated_incoming_master_connection_rejects_at_coverage_guard() {
    let f = fixture();
    let binding = f
        .boundaries
        .original_sources
        .iter()
        .find(|b| b.object == boundary::OriginalObject::Masters && b.original_element == 0)
        .unwrap();
    let a = external(&f.run, 1, binding, false).unwrap();
    let t = cell_key(&f.run, 1, &binding.cell).unwrap();
    let mut cs = f.components.clone();
    assert!(remove_join(&mut cs, a, t) > 0);
    assert!(!equalities(&cs).unwrap().contains(&pair(a, t)));
    assert!(cs.iter().map(|c| &c.id).eq(required_ids().iter()));
    let error = finish(cs)
        .err()
        .expect("missing incoming join was accepted");
    assert_eq!(
        error,
        "private original source/sink lacks SAME-node equality: step1/masters"
    );
}

#[test]
fn missing_authenticated_outgoing_master_connection_rejects_at_coverage_guard() {
    let f = fixture();
    let binding = f
        .boundaries
        .outgoing_state
        .iter()
        .find(|b| b.object == boundary::OriginalObject::Masters && b.original_element == 0)
        .unwrap();
    let a = external(&f.run, 2, binding, true).unwrap();
    let t = cell_key(&f.run, 2, &binding.cell).unwrap();
    let mut cs = f.components.clone();
    assert!(remove_join(&mut cs, a, t) > 0);
    assert!(!equalities(&cs).unwrap().contains(&pair(a, t)));
    assert!(cs.iter().map(|c| &c.id).eq(required_ids().iter()));
    let error = finish(cs)
        .err()
        .expect("missing outgoing join was accepted");
    assert_eq!(
        error,
        "private original source/sink lacks SAME-node equality: step2/masters"
    );
}
