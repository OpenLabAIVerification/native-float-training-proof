//! Redundant fresh-input packet coverage. These tests use the verifier-owned
//! full graph, public joins and actual arithmetic constraints, not fixture-loader
//! rejection. No cryptographic proof jobs are run by this test executable.
use std::{
    collections::{BTreeMap, HashMap},
    sync::OnceLock,
};
use zkml_reduction::{
    adamw_ssa::Program,
    private_training::{
        fp32_graph::{Graph, Node},
        tiny_transformer::{self as tiny, Role},
        tiny_transformer_inputs as inputs, tiny_transformer_layout as layout,
        tiny_transformer_model_graph as model,
        tiny_transformer_package::{JoinKind, Plan, RootRef},
    },
};

struct Fixture {
    recipe: model::Recipe,
    layout: layout::Layout,
    plan: Plan,
}
fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let recipe = model::recipe().unwrap();
        let layout = layout::plan(&recipe).unwrap();
        let plan = Plan::from_layout(&layout).unwrap();
        Fixture {
            recipe,
            layout,
            plan,
        }
    })
}
fn requirements(f: &Fixture) -> Vec<(Role, usize, usize, u32)> {
    f.recipe
        .inputs
        .groups
        .iter()
        .flat_map(|(role, ids)| {
            let expected = match role {
                Role::InitialAdamM | Role::InitialAdamV | Role::InitialCounters => Some(0),
                Role::InitialLearningRate => Some(inputs::LEARNING_RATE_BITS),
                Role::InitialFp8State(_) => Some(0),
                _ => None,
            };
            ids.iter().enumerate().filter_map(move |(coordinate, &id)| {
                expected.map(|value| {
                    let expected = if matches!(role, Role::InitialFp8State(_)) && coordinate < 3 {
                        inputs::FP32_ONE
                    } else {
                        value
                    };
                    (*role, coordinate, id, expected)
                })
            })
        })
        .collect()
}
fn assertions(f: &Fixture) -> BTreeMap<usize, (usize, usize, u32)> {
    let mut out = BTreeMap::new();
    for (node, instruction) in f.recipe.graph.nodes.iter().enumerate() {
        if let Node::AssertEqual { a, b } = *instruction {
            for (input, constant) in [(a, b), (b, a)] {
                if input < f.recipe.graph.input_len {
                    if let Node::Const { bits } = f.recipe.graph.nodes[constant] {
                        out.entry(input).or_insert((node, constant, bits));
                    }
                }
            }
        }
    }
    out
}
type Cell = (u8, usize, usize);
fn cell(root: RootRef, word: usize) -> Cell {
    match root {
        RootRef::Boundary(i) => (0, i, word),
        RootRef::Helper(i) => (1, i, word),
    }
}
#[derive(Default)]
struct Connections {
    ids: HashMap<Cell, usize>,
    parent: Vec<usize>,
}
impl Connections {
    fn id(&mut self, cell: Cell) -> usize {
        if let Some(&id) = self.ids.get(&cell) {
            return id;
        }
        let id = self.parent.len();
        self.ids.insert(cell, id);
        self.parent.push(id);
        id
    }
    fn root(&mut self, mut id: usize) -> usize {
        while self.parent[id] != id {
            self.parent[id] = self.parent[self.parent[id]];
            id = self.parent[id];
        }
        id
    }
    fn join(&mut self, a: Cell, b: Cell) {
        let a = self.id(a);
        let b = self.id(b);
        let ra = self.root(a);
        let rb = self.root(b);
        self.parent[ra] = rb;
    }
    fn connected(&mut self, a: Cell, b: Cell) -> bool {
        match (self.ids.get(&a).copied(), self.ids.get(&b).copied()) {
            (Some(a), Some(b)) => self.root(a) == self.root(b),
            _ => false,
        }
    }
}
#[test]
fn every_removed_raw_word_is_asserted_and_connected_to_its_committed_source() {
    let f = fixture();
    let required = requirements(f);
    assert_eq!(required.len(), 26_188);
    let assertions = assertions(f);
    let mut connections = Connections::default();
    for spec in &f.plan.joins {
        for pair in &spec.plan.pairs {
            connections.join(
                cell(spec.roots[pair.left_slot], pair.left_index),
                cell(spec.roots[pair.right_slot], pair.right_index),
            );
        }
    }
    let imports = f
        .layout
        .parts
        .iter()
        .map(|part| {
            part.input_nodes
                .iter()
                .enumerate()
                .map(|(i, &node)| (node, i))
                .collect::<HashMap<_, _>>()
        })
        .collect::<Vec<_>>();
    for &(role, coordinate, input, want) in &required {
        let &(assertion, _, got) = assertions
            .get(&input)
            .unwrap_or_else(|| panic!("missing raw equality {role:?}[{coordinate}]"));
        assert_eq!(got, want, "wrong equality {role:?}[{coordinate}]");
        let index = f
            .layout
            .parts
            .iter()
            .position(|p| p.first_node <= assertion && assertion < p.end_node)
            .expect("assertion must be in an arithmetic packet");
        let part = &f.layout.parts[index];
        let local_input = *imports[index]
            .get(&input)
            .expect("assertion operand must be an authenticated packet input");
        assert_eq!(part.port_nodes[local_input], input);
        let role_index = tiny::role_specs()
            .iter()
            .position(|s| s.role == role)
            .unwrap();
        assert!(
            connections.connected(
                cell(RootRef::Boundary(role_index), coordinate),
                cell(RootRef::Helper(f.layout.page_count + index), local_input)
            ),
            "missing source/page/replica/port route {role:?}[{coordinate}]"
        );
    }
    eprintln!(
        "elision coverage: {} exact raw equalities authenticated through unchanged joins",
        required.len()
    );
}

fn assertion_slice(f: &Fixture, input: usize, assertion: usize, constant: usize) -> Graph {
    let mut graph = Graph::new(1);
    let mut mapping = vec![usize::MAX; f.recipe.graph.nodes.len()];
    mapping[input] = 0;
    mapping[constant] = graph
        .append_node_remapped(f.recipe.graph.nodes[constant], &mapping)
        .unwrap();
    let output = graph
        .append_node_remapped(f.recipe.graph.nodes[assertion], &mapping)
        .unwrap();
    graph.outputs = vec![output];
    graph
}
fn is_subprogram_without_final_equality(valid: &Program, weakened: &Program) {
    assert_eq!(valid.wires, weakened.wires);
    assert_eq!(valid.mul, weakened.mul);
    assert_eq!(valid.byte_queries, weakened.byte_queries);
    assert_eq!(valid.linear.len(), weakened.linear.len() + 1);
    assert_eq!(
        &valid.linear[..valid.linear.len() - 1],
        weakened.linear.as_slice()
    );
}
#[test]
fn remaining_numerical_equalities_reject_consistent_finite_mutants_and_the_delete_mutant_passes() {
    let f = fixture();
    let assertions = assertions(f);
    let mut tested = 0;
    for (role, coordinate, input, want) in requirements(f) {
        let representative = match role {
            Role::InitialAdamM | Role::InitialAdamV => coordinate == 0 || coordinate == 791,
            Role::InitialCounters | Role::InitialLearningRate => true,
            Role::InitialFp8State(_) => {
                [0, 1, 2, 3, 4, 1026, 1027, 1028, 2050, 2051, 2052, 3074].contains(&coordinate)
            }
            _ => false,
        };
        if !representative {
            continue;
        }
        let &(assertion, constant, _) = &assertions[&input];
        let graph = assertion_slice(f, input, assertion, constant);
        let honest = graph.compile(&[want]).unwrap();
        honest.circuit.check().unwrap();
        let mut weakened = graph.clone();
        weakened.nodes.pop();
        weakened.outputs = vec![0];
        for wrong in [want ^ 1, want ^ 0x8000_0000] {
            // This coherent forged witness satisfies every input-range/finite
            // and constant-decomposition gate. Only the actual inherited raw
            // equality is absent in the mutation control.
            let forged = weakened.compile(&[wrong]).unwrap();
            forged.circuit.check().unwrap();
            is_subprogram_without_final_equality(&honest.circuit.program, &forged.circuit.program);
            assert!(
                honest
                    .circuit
                    .program
                    .check(&forged.circuit.witness)
                    .is_err(),
                "accepted {role:?}[{coordinate}]={wrong:08x}"
            );
            assert!(graph.eval(&[wrong]).is_err());
        }
        tested += 1;
    }
    assert_eq!(tested, 104);
    eprintln!(
        "{tested} inherited equalities: two coherent finite mutations each reject; deleting each equality accepts the control"
    );
}
#[test]
fn full_executor_refuses_changed_fresh_state_and_nonfinite_encodings() {
    let f = fixture();
    let words = layout::zero_control_inputs(&f.recipe);
    f.recipe.graph.eval(&words).unwrap();
    for (role, coordinate, input, want) in requirements(f) {
        let representative = match role {
            Role::InitialAdamM | Role::InitialAdamV => coordinate == 0 || coordinate == 791,
            Role::InitialCounters | Role::InitialLearningRate => true,
            Role::InitialFp8State(_) => [0, 1, 2, 3, 1027, 2051, 3074].contains(&coordinate),
            _ => false,
        };
        if representative {
            for wrong in [want ^ 1, want ^ 0x8000_0000, 0x7fc0_0000] {
                let mut bad = words.clone();
                bad[input] = wrong;
                assert!(
                    f.recipe.graph.eval(&bad).is_err(),
                    "whole graph accepted {role:?}[{coordinate}]"
                );
            }
        }
    }
}
#[test]
fn reduced_policy_keeps_tokens_and_key_split_and_rejects_removed_contexts() {
    use zkml_reduction::{
        adamw_native_private_pcs::{self as pcs, Root},
        hash_pcs::LigeroCommitment,
    };
    let roots = (0..35)
        .map(|i| Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([i + 1; 32], true),
        })
        .collect::<Vec<_>>();
    let expected = tiny::statement_with_roots([0x42; 32], &roots).unwrap();
    assert_eq!(
        inputs::components_for(tiny::ExecutionStep::Fresh),
        [
            inputs::Component::TokenBinding,
            inputs::Component::TrainingKeySplit
        ]
    );
    assert_eq!(
        inputs::components_for(tiny::ExecutionStep::CarriedSecond),
        inputs::components_for(tiny::ExecutionStep::Fresh)
    );
    let removed = inputs::DIAGNOSTIC_COMPONENTS
        .iter()
        .copied()
        .filter(|c| !inputs::COMPONENTS.contains(c))
        .collect::<Vec<_>>();
    assert_eq!(removed.len(), 9);
    for c in removed {
        assert_eq!(inputs::context(&expected, c), Err(inputs::Error::Component));
    }
    let f = fixture();
    assert_eq!(
        f.plan.events.len(),
        f.layout.parts.len() + f.plan.joins.len() + 2
    );
    // The numerical graph/layout are unchanged by this event-policy change.
    assert_eq!(f.plan.graph_sha256, f.recipe.graph.digest().unwrap());
    assert_eq!(
        f.plan
            .events
            .iter()
            .filter(|e| matches!(
                e,
                zkml_reduction::private_training::tiny_transformer_package::Event::Input(_)
            ))
            .count(),
        2
    );
    let source = f
        .plan
        .joins
        .iter()
        .find(|j| j.kind == JoinKind::Sources)
        .unwrap();
    for &(role, _, _, _) in &requirements(f) {
        let index = tiny::role_specs()
            .iter()
            .position(|s| s.role == role)
            .unwrap();
        assert!(source.roots.contains(&RootRef::Boundary(index)));
    }
}
