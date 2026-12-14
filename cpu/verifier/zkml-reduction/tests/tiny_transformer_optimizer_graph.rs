//! Exact operation-graph checks, not cryptographic proof acceptance.
use ark_ff::One;
use std::path::Path;
use zkml_reduction::goldilocks::Goldilocks as B;
use zkml_reduction::private_training::{
    fp32_graph::{Graph, Node},
    tiny_transformer::parameters,
    tiny_transformer_optimizer_graph as opt,
};

fn zero_values() -> opt::Values {
    opt::Values {
        weights: vec![0; opt::COORDINATES],
        gradients: vec![0; opt::COORDINATES],
        m0: vec![0; opt::COORDINATES],
        v0: vec![0; opt::COORDINATES],
        counters: [0; 3],
        learning_rate: opt::LEARNING_RATE_BITS,
    }
}

#[test]
fn full_tree_uses_raw_words_and_constrains_the_fresh_state() {
    let recipe = opt::recipe().unwrap();
    assert_eq!(recipe.graph.input_len, opt::INPUT_WORDS);
    assert_eq!(recipe.graph.outputs.len(), opt::OUTPUT_WORDS);
    let mut input = zero_values();
    // Tiny and non-BF16-grid masters and gradients are valid raw inputs.
    input.weights[0] = 0x0080_0001;
    input.gradients[0] = 0x3e80_0001;
    input.gradients[1] = 0x8000_0001;
    let values = recipe.graph.eval(&input.ordered().unwrap()).unwrap();
    assert_eq!(values[recipe.outputs.clipped[0]], input.gradients[0]);
    assert_eq!(values[recipe.outputs.clipped[1]], input.gradients[1]);
    assert_eq!(recipe.outputs.counters.map(|id| values[id]), [1; 3]);
    assert_eq!(
        values[recipe.outputs.learning_rate],
        opt::LEARNING_RATE_BITS
    );
    for counter in 0..3 {
        let mut changed = input.clone();
        changed.counters[counter] = 1;
        assert!(recipe.graph.eval(&changed.ordered().unwrap()).is_err());
    }
    for (moment, raw) in [(0, 1), (1, 0x8000_0000)] {
        let mut changed = input.clone();
        if moment == 0 {
            changed.m0[791] = raw;
        } else {
            changed.v0[791] = raw;
        }
        assert!(recipe.graph.eval(&changed.ordered().unwrap()).is_err());
    }
    input.learning_rate ^= 1;
    assert!(recipe.graph.eval(&input.ordered().unwrap()).is_err());
}

#[test]
fn zero_gradients_have_finite_selected_clipping_and_no_decay_on_gains_or_embedding() {
    let recipe = opt::recipe().unwrap();
    let mut input = zero_values();
    input.weights.fill(0.25f32.to_bits());
    let values = recipe.graph.eval(&input.ordered().unwrap()).unwrap();
    assert_eq!(values[recipe.outputs.norm], 0);
    for parameter in parameters() {
        for coordinate in parameter.offset..parameter.offset + parameter.words {
            assert_eq!(values[recipe.outputs.clipped[coordinate]], 0);
            if parameter.weight_decay {
                assert_ne!(
                    values[recipe.outputs.weights1[coordinate]],
                    input.weights[coordinate]
                );
            } else {
                assert_eq!(
                    values[recipe.outputs.weights1[coordinate]],
                    input.weights[coordinate]
                );
            }
        }
    }
}

#[test]
fn graph_append_validates_endpoints_and_does_not_materialize_input_dependent_constants() {
    let recipe = opt::recipe().unwrap();
    let mut graph = Graph::new(opt::INPUT_WORDS);
    let outputs = opt::append(&mut graph, &recipe.inputs).unwrap();
    graph.outputs = outputs.ordered();
    assert_eq!(graph.digest().unwrap(), recipe.graph.digest().unwrap());
    assert!(
        graph
            .nodes
            .iter()
            .filter_map(|node| match node {
                Node::Const { bits } => Some(*bits),
                _ => None,
            })
            .all(|bits| [
                0,
                1,
                0x3f80_0000,
                opt::LEARNING_RATE_BITS,
                opt::NEGATIVE_LEARNING_RATE_BITS,
                0x3f66_6666,
                0x3f73_3333,
                0x3dcc_cccd,
                0x3d4c_cccd,
                0x322b_cc77
            ]
            .contains(&bits))
    );
    let mut invalid = recipe.inputs.clone();
    invalid.gradients.pop();
    assert!(opt::append(&mut graph, &invalid).is_err());
}

#[test]
fn native_outer_norm_association_adds_embedding_before_head() {
    let recipe = opt::recipe().unwrap();
    let mut input = zero_values();
    input.gradients[0] = 43f32.to_bits();
    input.gradients[664] = 99f32.to_bits();
    input.gradients[728] = 4096f32.to_bits();
    let values = recipe.graph.eval(&input.ordered().unwrap()).unwrap();
    let prefix = 43f32 * 43f32;
    let embedding = 99f32 * 99f32;
    let head = 4096f32 * 4096f32;
    let native = ((prefix + embedding) + head).sqrt().to_bits();
    let swapped = ((prefix + head) + embedding).sqrt().to_bits();
    assert_ne!(native, swapped);
    assert_eq!(values[recipe.outputs.norm], native);
}

#[test]
fn a_native_leaf_reduction_compiles_to_constraints_and_rejects_a_changed_output() {
    let recipe = opt::recipe().unwrap();
    let mut input = zero_values();
    for coordinate in 640..648 {
        input.gradients[coordinate] = (0.125f32 * (coordinate - 639) as f32).to_bits() + 1;
    }
    let subgraph = recipe
        .graph
        .subgraph(&[recipe.outputs.leaf_sums[7]])
        .unwrap();
    let projected = subgraph.project_inputs(&input.ordered().unwrap()).unwrap();
    let mut compiled = subgraph.graph.compile(&projected).unwrap();
    compiled.circuit.check().unwrap();
    let raw = compiled.output_words[0].raw;
    compiled.circuit.witness[raw] += B::one();
    assert!(compiled.circuit.check().is_err());
}

fn read_manifest(dir: &Path, filename: &str) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(dir.join(filename)).unwrap()).unwrap()
}

fn words(dir: &Path, manifest: &serde_json::Value, prefix: &str) -> Vec<u32> {
    let mut result = Vec::new();
    for parameter in parameters() {
        let path = format!("{prefix}{}[<flat index 0>]", parameter.path);
        let leaf = manifest["leaves"]
            .as_array()
            .unwrap()
            .iter()
            .find(|leaf| leaf["path"].as_str() == Some(&path))
            .unwrap();
        assert_eq!(leaf["dtype"], "float32");
        let bytes = std::fs::read(dir.join(leaf["file"].as_str().unwrap())).unwrap();
        assert_eq!(bytes.len(), parameter.words * 4);
        result.extend(
            bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap())),
        );
    }
    result
}

fn scalar(dir: &Path, manifest: &serde_json::Value, path: &str) -> u32 {
    let leaf = manifest["leaves"]
        .as_array()
        .unwrap()
        .iter()
        .find(|leaf| leaf["path"].as_str() == Some(path))
        .unwrap();
    let bytes = std::fs::read(dir.join(leaf["file"].as_str().unwrap())).unwrap();
    u32::from_le_bytes(bytes.try_into().unwrap())
}

/// The benchmark inputs/outputs are declassified artifacts. The recipe itself
/// never loads their values or branches on which benchmark supplied an input.
#[test]
#[ignore = "requires TINY_TRANSFORMER_NATIVE_ROOT pointing to canonical raw artifacts"]
fn every_native_optimizer_output_word_matches_both_canonical_fixtures() {
    let root = std::env::var_os("TINY_TRANSFORMER_NATIVE_ROOT").unwrap();
    let recipe = opt::recipe().unwrap();
    // These norm expectations were independently obtained by directly invoking
    // the unchanged recorded native norm objects, not an instrumented step.
    for (fixture, native_norm) in [
        ("ordinary-final-001", 0x40a6_3b86),
        ("repeated-final-001", 0x4102_26fb),
    ] {
        let fixture_dir = Path::new(&root).join(fixture);
        let initial = fixture_dir.join("initial");
        let output = fixture_dir.join("repetition-00");
        let initial_manifest = read_manifest(&initial, "tree.json");
        let output_manifest = read_manifest(&output, "outputs.json");
        let values = opt::Values {
            weights: words(&initial, &initial_manifest, "[0]"),
            gradients: words(&output, &output_manifest, "[1]"),
            m0: words(&initial, &initial_manifest, "[1].inner_state[1].mu"),
            v0: words(&initial, &initial_manifest, "[1].inner_state[1].nu"),
            counters: [
                scalar(&initial, &initial_manifest, "[1].count"),
                scalar(
                    &initial,
                    &initial_manifest,
                    "[1].hyperparams_states['learning_rate'].count",
                ),
                scalar(&initial, &initial_manifest, "[1].inner_state[1].count"),
            ],
            learning_rate: scalar(
                &initial,
                &initial_manifest,
                "[1].hyperparams['learning_rate']",
            ),
        };
        let evaluated = recipe.graph.eval(&values.ordered().unwrap()).unwrap();
        assert_eq!(evaluated[recipe.outputs.norm], native_norm);
        for (name, ids, prefix) in [
            ("m1", &recipe.outputs.m1, "[3].inner_state[1].mu"),
            ("v1", &recipe.outputs.v1, "[3].inner_state[1].nu"),
            ("update", &recipe.outputs.update, "[4]"),
            ("weights1", &recipe.outputs.weights1, "[2]"),
        ] {
            let expected = words(&output, &output_manifest, prefix);
            for (coordinate, (&id, &want)) in ids.iter().zip(&expected).enumerate() {
                assert_eq!(
                    evaluated[id], want,
                    "{fixture} {name} coordinate {coordinate}"
                );
            }
        }
        for (id, path) in recipe.outputs.counters.iter().zip([
            "[3].count",
            "[3].hyperparams_states['learning_rate'].count",
            "[3].inner_state[1].count",
        ]) {
            assert_eq!(evaluated[*id], scalar(&output, &output_manifest, path));
        }
        assert_eq!(
            evaluated[recipe.outputs.learning_rate],
            scalar(
                &output,
                &output_manifest,
                "[3].hyperparams['learning_rate']"
            )
        );
        eprintln!(
            "{fixture}: all 792 m/v/update/master words match; norm={:08x}; graph nodes={}",
            evaluated[recipe.outputs.norm],
            recipe.graph.nodes.len()
        );
    }
}
