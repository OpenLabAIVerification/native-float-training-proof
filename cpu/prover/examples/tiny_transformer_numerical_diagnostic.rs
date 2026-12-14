//! Development-only diagnostic: no proof generation or acceptance.
//! Copy unchanged to examples/ in baseline and candidate profiling copies.
#[path = "tiny_transformer_stream/carried_fixture.rs"]
mod carried_fixture;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
use zkml_reduction::private_training::{
    fp32_graph::{Node, Op},
    tiny_transformer::{self as tiny, BindingValue, ExecutionStep, Role},
    tiny_transformer_inputs as integer_inputs, tiny_transformer_layout as layout,
    tiny_transformer_model_graph as model, tiny_transformer_package as package,
};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn words_digest(words: &[u32]) -> String {
    let mut hash = Sha256::new();
    for word in words {
        hash.update(word.to_le_bytes());
    }
    hex(&hash.finalize())
}
fn captured_output_masks() -> HashMap<Role, Vec<bool>> {
    let mut masks = tiny::role_specs()
        .into_iter()
        .map(|s| (s.role, vec![false; s.words]))
        .collect::<HashMap<_, _>>();
    for binding in tiny::return_bindings() {
        if let BindingValue::Committed(view) = binding.value {
            masks.get_mut(&view.role).unwrap()[view.offset..view.offset + view.words].fill(true);
        }
    }
    masks
}
fn inspect(base: &Path, step: ExecutionStep) -> Result<Value, String> {
    // Existing frozen-fixture reader authenticates manifest/leaf hashes, checks
    // every captured numerical return and the integer training-key split, and
    // explicitly fills only Labels/GradientNorm/ClippedGradients from the recipe.
    // Those derived fields are not misreported below as native captures.
    let roles = carried_fixture::load_step(base, step)?;
    let recipe = model::recipe_for(step).map_err(|e| format!("recipe: {e:?}"))?;
    let l = layout::plan(&recipe).map_err(|e| format!("layout: {e:?}"))?;
    let plan = package::Plan::from_layout(&l).map_err(|e| format!("plan: {e:?}"))?;
    let specs = tiny::role_specs();
    let role_index = |role| specs.iter().position(|s| s.role == role).unwrap();
    let mut inputs = vec![0; model::INPUT_WORDS];
    for (role, nodes) in &recipe.inputs.groups {
        for (&id, &word) in nodes.iter().zip(&roles[role_index(*role)]) {
            inputs[id] = word;
        }
    }
    let values = recipe
        .graph
        .eval(&inputs)
        .map_err(|e| format!("eval: {e:?}"))?;
    let masks = captured_output_masks();
    let mut comparisons = Vec::new();
    let mut mismatch_count = 0usize;
    let mut captured_words = 0usize;
    for (role, ids) in &recipe.outputs {
        let expected = &roles[role_index(*role)];
        let actual = ids.iter().map(|&id| values[id]).collect::<Vec<_>>();
        let differences = actual
            .iter()
            .zip(expected)
            .enumerate()
            .filter_map(|(i, (&got, &want))| {
                (got != want).then_some(json!({
                    "coordinate":i, "got":format!("{got:08x}"), "want":format!("{want:08x}")
                }))
            })
            .collect::<Vec<_>>();
        let captured = masks[role].iter().filter(|&&flag| flag).count();
        captured_words += captured;
        mismatch_count += differences.len();
        comparisons.push(json!({
            "role":format!("{role:?}"), "words":actual.len(),
            "captured_native_words":captured, "recipe_derived_words":actual.len()-captured,
            "declared_sha256":words_digest(&actual), "fixture_sha256":words_digest(expected),
            "equal":differences.is_empty(), "mismatches":differences
        }));
    }
    let key: [u32; 2] = roles[role_index(Role::InitialTrainingKey)]
        .clone()
        .try_into()
        .map_err(|_| "initial key shape")?;
    let actual_key = integer_inputs::next_training_key(key).to_vec();
    let expected_key = &roles[role_index(Role::NextTrainingKey)];
    let key_equal = actual_key == *expected_key;
    mismatch_count += usize::from(!key_equal);
    captured_words += actual_key.len();
    comparisons.push(json!({"role":"NextTrainingKey", "words":actual_key.len(),
        "captured_native_words":actual_key.len(), "recipe_derived_words":0,
        "declared_sha256":words_digest(&actual_key), "fixture_sha256":words_digest(expected_key),
        "equal":key_equal}));

    let mut operation_counts = HashMap::<String, usize>::new();
    let mut minimum_normal_hits = Vec::new();
    let mut subnormal_results = 0usize;
    for (id, node) in recipe.graph.nodes.iter().enumerate() {
        if let Node::Operation { op, a, b, c } = *node {
            *operation_counts.entry(format!("{op:?}")).or_default() += 1;
            if matches!(op, Op::Mul | Op::Div | Op::Fma) {
                let magnitude = values[id] & 0x7fff_ffff;
                if magnitude > 0 && magnitude < 0x0080_0000 {
                    subnormal_results += 1;
                }
                if magnitude == 0x0080_0000 {
                    minimum_normal_hits.push(json!({
                        "node":id, "op":format!("{op:?}"),
                        "a":format!("{:08x}", values[a]),
                        "b":b.map(|i| format!("{:08x}", values[i])),
                        "c":c.map(|i| format!("{:08x}", values[i])),
                        "declared_raw_rounded_result":format!("{:08x}", values[id])
                    }));
                }
            }
        }
    }
    let count_event = |which| {
        plan.events
            .iter()
            .filter(|e| match (which, e) {
                (0, package::Event::Input(_))
                | (1, package::Event::WordJoin(_))
                | (2, package::Event::Arithmetic(_)) => true,
                _ => false,
            })
            .count()
    };
    Ok(json!({
        "fixture":base.file_name().unwrap().to_string_lossy(), "step":format!("{step:?}"),
        "graph":{"sha256":hex(&recipe.graph.digest().map_err(|e|format!("digest: {e:?}"))?),
            "nodes":recipe.graph.nodes.len(), "input_words":recipe.graph.input_len,
            "output_nodes":recipe.graph.outputs.len(), "operation_counts":operation_counts},
        "layout":{"sha256":hex(&l.digest()), "graph_nodes":l.graph_nodes,
            "source_words":l.source_words, "pages":l.page_count, "parts":l.parts.len(),
            "source_roles":l.sources.len(), "output_roles":l.outputs.len()},
        "package_plan":{"sha256":hex(&plan.digest()), "helpers":plan.helpers.len(),
            "joins":plan.joins.len(), "events":plan.events.len(),
            "input_events":count_event(0), "word_join_events":count_event(1),
            "arithmetic_events":count_event(2), "endpoint_roots":plan.expected_openings.len(),
            "expected_endpoint_native_openings":plan.expected_openings.iter().sum::<usize>()},
        "output_comparisons":comparisons, "captured_output_words_compared":captured_words,
        "mismatch_count":mismatch_count, "all_captured_outputs_equal":mismatch_count==0,
        "minimum_normal_scan":{"scope":"original full numerical graph, before packet compilation; declared rounded Mul/Div/Fma outputs at either signed minimum normal; hits are candidates, not proof of native discrepancy",
            "hit_count":minimum_normal_hits.len(), "hits":minimum_normal_hits,
            "subnormal_raw_results":subnormal_results},
        "scope":"frozen public fixtures only; no arbitrary-input native equivalence, proof acceptance, soundness or ZK claim"
    }))
}
fn run() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 1 {
        return Err("usage: tiny_transformer_numerical_diagnostic CARRIED_NATIVE_ROOT".into());
    }
    let native = Path::new(&args[0]);
    let mut results = Vec::new();
    for fixture in ["ordinary", "repeated-token"] {
        for step in [ExecutionStep::Fresh, ExecutionStep::CarriedSecond] {
            results.push(inspect(&native.join(fixture), step)?);
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"diagnostic_version":1,"results":results})).unwrap()
    );
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("diagnostic failed: {error}");
        std::process::exit(1);
    }
}
