//! Whole numerical execution checks. These do not produce or accept proofs.
use std::{collections::HashMap, path::Path};
use zkml_reduction::private_training::{
    tiny_transformer::{self as tiny, BindingValue, Role},
    tiny_transformer_model_graph as model,
};

fn captured(
    dir: &Path,
    filename: &str,
    bindings: Vec<tiny::Binding>,
) -> HashMap<Role, Vec<Option<u32>>> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(filename)).unwrap()).unwrap();
    let mut roles = tiny::role_specs()
        .into_iter()
        .map(|spec| (spec.role, vec![None; spec.words]))
        .collect::<HashMap<_, _>>();
    for binding in bindings {
        let leaf = manifest["leaves"]
            .as_array()
            .unwrap()
            .iter()
            .find(|leaf| leaf["path"].as_str() == Some(binding.path.as_str()))
            .unwrap_or_else(|| panic!("missing {}", binding.path));
        assert_eq!(leaf["dtype"].as_str(), Some(binding.dtype));
        let bytes = std::fs::read(dir.join(leaf["file"].as_str().unwrap())).unwrap();
        let words = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        match binding.value {
            BindingValue::Committed(view) => {
                assert_eq!(words.len(), view.words);
                for (offset, &word) in words.iter().enumerate() {
                    let cell = &mut roles.get_mut(&view.role).unwrap()[view.offset + offset];
                    if let Some(previous) = cell {
                        assert_eq!(*previous, word, "native alias {:?} {}", view.role, offset);
                    }
                    *cell = Some(word);
                }
            }
            BindingValue::PublicFp32(expected) => assert_eq!(words, expected),
        }
    }
    roles
}

#[test]
fn all_model_outputs_have_complete_roles_and_zero_control_is_finite() {
    let recipe = model::recipe().unwrap();
    assert_eq!(recipe.graph.input_len, model::INPUT_WORDS);
    assert_eq!(
        recipe
            .inputs
            .groups
            .iter()
            .map(|(_, ids)| ids.len())
            .sum::<usize>(),
        model::INPUT_WORDS
    );
    let mut words = vec![0; model::INPUT_WORDS];
    words[..4].copy_from_slice(&[0, 1, 2, 3]);
    for &id in &recipe.inputs.masters[640..664] {
        words[id] = 1f32.to_bits();
    }
    for state in &recipe.inputs.fp8 {
        for &id in &state[..3] {
            words[id] = 1f32.to_bits();
        }
    }
    words[recipe.inputs.learning_rate] = 0x3a1d4952;
    let values = recipe.graph.eval(&words).unwrap();
    let role = |wanted| &recipe.outputs.iter().find(|(r, _)| *r == wanted).unwrap().1;
    assert_eq!(role(Role::RawParameterGradients).len(), 792);
    assert!(
        role(Role::RawParameterGradients)
            .iter()
            .all(|&id| values[id] & 0x7fffffff == 0)
    );
    assert!(f32::from_bits(values[role(Role::Loss)[0]]).is_finite());
    for (&id, &master) in role(Role::UpdatedMasters)
        .iter()
        .zip(&recipe.inputs.masters)
    {
        assert_eq!(values[id], words[master]);
    }
    for (r, ids) in &recipe.outputs {
        let spec = tiny::role_specs()
            .into_iter()
            .find(|s| s.role == *r)
            .unwrap();
        assert_eq!(ids.len(), spec.words);
    }
    // This successful executor control cannot enable proof acceptance.
    assert!(recipe.graph.nodes.len() > model::INPUT_WORDS);
}

#[test]
#[ignore = "requires TINY_TRANSFORMER_NATIVE_ROOT with frozen canonical raw artifacts"]
fn every_numerical_return_word_matches_both_frozen_native_fixtures() {
    let native = std::env::var_os("TINY_TRANSFORMER_NATIVE_ROOT").unwrap();
    let recipe = model::recipe().unwrap();
    for (fixture, native_norm) in [
        ("ordinary-final-001", 0x40a63b86),
        ("repeated-final-001", 0x410226fb),
    ] {
        let root = Path::new(&native).join(fixture);
        let initial = captured(&root.join("initial"), "tree.json", tiny::initial_bindings());
        let returned = captured(
            &root.join("repetition-00"),
            "outputs.json",
            tiny::return_bindings(),
        );
        let mut words = vec![0; model::INPUT_WORDS];
        for (role, ids) in &recipe.inputs.groups {
            for (&id, value) in ids.iter().zip(&initial[role]) {
                words[id] = value.expect("complete native source");
            }
        }
        let values = recipe.graph.eval(&words).unwrap();
        let mut compared = 0;
        let mut errors = Vec::new();
        for (role, ids) in &recipe.outputs {
            for (coordinate, (&id, want)) in ids.iter().zip(&returned[role]).enumerate() {
                if let Some(want) = want {
                    compared += 1;
                    if values[id] != *want && errors.len() < 100 {
                        errors.push(format!(
                            "{role:?}[{coordinate}] got{:08x} want{want:08x}",
                            values[id]
                        ));
                    }
                }
            }
        }
        let norm = recipe
            .outputs
            .iter()
            .find(|(role, _)| *role == Role::GradientNorm)
            .unwrap()
            .1[0];
        assert_eq!(
            values[norm], native_norm,
            "{fixture} norm; first differences {errors:?}"
        );
        assert!(errors.is_empty(), "{fixture}: {errors:?}");
        eprintln!(
            "{fixture}: {compared} native output words match; {} nodes, {} numerical input words",
            recipe.graph.nodes.len(),
            recipe.graph.input_len
        );
        if let Some(dir) = std::env::var_os("TINY_TRANSFORMER_MODEL_DIAGNOSTICS") {
            let dir = Path::new(&dir).join(fixture);
            std::fs::create_dir_all(&dir).unwrap();
            for (name, ids) in &recipe.stages {
                let bytes = ids
                    .iter()
                    .flat_map(|&id| values[id].to_le_bytes())
                    .collect::<Vec<_>>();
                std::fs::write(dir.join(format!("{name}.bin")), bytes).unwrap();
            }
        }
    }
}
