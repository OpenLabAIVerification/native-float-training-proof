//! Exact loader for the two explicitly public, frozen native carried fixtures.
//!
//! This is a development-fixture reader, not a checkpoint acceptance boundary.
//! Every captured output is compared with the selected numerical recipe; only
//! Labels, GradientNorm and ClippedGradients may be filled from that recipe.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::Read,
    path::{Component, Path},
};
use zkml_reduction::private_training::{
    tiny_transformer::{self as tiny, Binding, BindingValue, ExecutionStep, Role},
    tiny_transformer_inputs as integer_inputs, tiny_transformer_model_graph as model,
};

const APPROVAL: &str =
    include_str!("../../../python/marin_fp8_cpu/tiny_transformer/CARRIED_REFERENCE.json");
const APPROVAL_SHA256: &str =
    include_str!("../../../python/marin_fp8_cpu/tiny_transformer/CARRIED_REFERENCE.sha256");

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn read(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let mut data = Vec::new();
    File::open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?
        .take(limit as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() > limit {
        return Err(format!("{} exceeds {limit} bytes", path.display()));
    }
    Ok(data)
}

/// Python json.dumps(..., sort_keys=True)'s default separators. All strings in
/// this frozen format are ASCII: binding paths, filenames, dtypes and hex SHA.
fn python_json(value: &Value) -> Result<String, String> {
    match value {
        Value::Array(values) => Ok(format!(
            "[{}]",
            values
                .iter()
                .map(python_json)
                .collect::<Result<Vec<_>, _>>()?
                .join(", ")
        )),
        Value::Object(values) => {
            let mut keys = values.keys().collect::<Vec<_>>();
            keys.sort();
            Ok(format!(
                "{{{}}}",
                keys.into_iter()
                    .map(|key| Ok(format!(
                        "{}: {}",
                        python_json(&Value::String(key.clone()))?,
                        python_json(&values[key])?
                    )))
                    .collect::<Result<Vec<_>, String>>()?
                    .join(", ")
            ))
        }
        Value::String(value) if !value.is_ascii() => {
            Err("non-ASCII string in frozen public manifest".into())
        }
        _ => serde_json::to_string(value).map_err(|e| format!("manifest canonical encoding: {e}")),
    }
}

fn stage(role: Role) -> &'static str {
    match role {
        Role::Labels | Role::Tokens => "TokenBinding",
        Role::Loss | Role::RawParameterGradients | Role::RawFp8Overwrite(_) => "ModelLossBackward",
        Role::GradientNorm | Role::ClippedGradients => "GlobalClipping",
        Role::NextTrainingKey | Role::InitialTrainingKey => "TrainingKeySplit",
        _ => "AdamWAndState",
    }
}

fn capture(
    directory: &Path,
    expected: &Value,
    boundary: &str,
    bindings: Vec<Binding>,
    roles: &mut HashMap<Role, Vec<Option<u32>>>,
) -> Result<HashSet<Role>, String> {
    let raw = read(&directory.join("tree.json"), 1 << 20)?;
    let expected_file = expected[format!("{boundary}_manifest_sha256")]
        .as_str()
        .ok_or("approval manifest digest missing")?;
    let actual_file = hex(&Sha256::digest(&raw));
    if actual_file != expected_file {
        return Err(format!(
            "{boundary} manifest file SHA: expected {expected_file}, observed {actual_file}"
        ));
    }
    let manifest: Value =
        serde_json::from_slice(&raw).map_err(|e| format!("{boundary} manifest JSON: {e}"))?;
    if manifest["byte_order"].as_str() != Some("little") {
        return Err(format!("{boundary} manifest byte order"));
    }
    let leaves = manifest["leaves"]
        .as_array()
        .ok_or("manifest leaves missing")?;
    if leaves.len() != bindings.len() {
        return Err(format!(
            "{boundary} leaf inventory: expected {}, observed {}",
            bindings.len(),
            leaves.len()
        ));
    }
    let stripped = leaves
        .iter()
        .map(|leaf| {
            let mut leaf = leaf
                .as_object()
                .cloned()
                .ok_or("manifest leaf is not an object")?;
            leaf.remove("file");
            Ok(Value::Object(leaf))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let aggregate = hex(&Sha256::digest(
        python_json(&Value::Array(stripped))?.as_bytes(),
    ));
    let expected_tree = expected[format!("{boundary}_tree_sha256")]
        .as_str()
        .ok_or("approval tree digest missing")?;
    if manifest["sha256"].as_str() != Some(aggregate.as_str()) || aggregate != expected_tree {
        return Err(format!(
            "{boundary} manifest aggregate SHA: expected {expected_tree}, observed {aggregate}"
        ));
    }
    let mut seen = HashSet::new();
    let mut files = HashSet::new();
    let mut captured_roles = HashSet::new();
    for binding in bindings {
        let context = format!("{boundary} path={}", binding.path);
        let matching = leaves
            .iter()
            .filter(|leaf| leaf["path"].as_str() == Some(binding.path.as_str()))
            .collect::<Vec<_>>();
        if matching.len() != 1 || !seen.insert(binding.path.clone()) {
            return Err(format!("{context}: duplicate or absent leaf"));
        }
        let leaf = matching[0];
        let shape = binding
            .shape
            .iter()
            .copied()
            .map(Value::from)
            .collect::<Vec<_>>();
        if leaf["dtype"].as_str() != Some(binding.dtype) || leaf["shape"].as_array() != Some(&shape)
        {
            return Err(format!(
                "{context}: expected dtype={} shape={:?}, observed dtype={} shape={}",
                binding.dtype, binding.shape, leaf["dtype"], leaf["shape"]
            ));
        }
        let count = binding
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| format!("{context}: shape overflow"))?;
        let length = count
            .checked_mul(4)
            .ok_or_else(|| format!("{context}: byte overflow"))?;
        if leaf["bytes"].as_u64() != Some(length as u64) || leaf["finite"].as_bool() != Some(true) {
            return Err(format!("{context}: byte count or finite flag"));
        }
        let filename = leaf["file"]
            .as_str()
            .ok_or_else(|| format!("{context}: filename missing"))?;
        let name = Path::new(filename);
        if name.components().count() != 1
            || !matches!(name.components().next(), Some(Component::Normal(_)))
            || !files.insert(filename.to_owned())
        {
            return Err(format!("{context}: invalid or aliased filename"));
        }
        let bytes = read(&directory.join(name), length)?;
        let actual_sha = hex(&Sha256::digest(&bytes));
        if bytes.len() != length || leaf["sha256"].as_str() != Some(actual_sha.as_str()) {
            return Err(format!(
                "{context}: leaf integrity, expected {} bytes SHA={}, observed {} bytes SHA={actual_sha}",
                length,
                leaf["sha256"],
                bytes.len()
            ));
        }
        let words = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        if binding.dtype == "float32" && words.iter().any(|&v| !f32::from_bits(v).is_finite()) {
            return Err(format!("{context}: nonfinite FP32 captured word"));
        }
        match binding.value {
            BindingValue::Committed(view) => {
                let cells = roles
                    .get_mut(&view.role)
                    .ok_or_else(|| format!("{context}: absent role {:?}", view.role))?;
                let end = view
                    .offset
                    .checked_add(view.words)
                    .ok_or_else(|| format!("{context}: view overflow"))?;
                let target = cells
                    .get_mut(view.offset..end)
                    .ok_or_else(|| format!("{context}: invalid {:?} view", view.role))?;
                if words.len() != target.len() {
                    return Err(format!("{context}: role {:?} view length", view.role));
                }
                for (index, (cell, word)) in target.iter_mut().zip(words).enumerate() {
                    if let Some(old) = *cell {
                        if old != word {
                            return Err(format!(
                                "{context}: stage={} role={:?} word={} aliased captured outputs disagree: 0x{old:08x} versus 0x{word:08x}",
                                stage(view.role),
                                view.role,
                                view.offset + index
                            ));
                        }
                    }
                    *cell = Some(word);
                }
                captured_roles.insert(view.role);
            }
            BindingValue::PublicFp32(expected) => {
                if words != expected {
                    return Err(format!("{context}: public loss-mask words disagree"));
                }
            }
        }
    }
    Ok(captured_roles)
}

/// Load one pinned public step from `native/{ordinary,repeated-token}`.
/// Captured words are never repaired from graph evaluation.
pub fn load_step(base: &Path, step: ExecutionStep) -> Result<Vec<Vec<u32>>, String> {
    let number = match step {
        ExecutionStep::Fresh => 1,
        ExecutionStep::CarriedSecond => 2,
    };
    let context = format!(
        "public carried fixture step={number} base={}",
        base.display()
    );
    load_step_inner(base, step, number).map_err(|e| format!("{context}: {e}"))
}

fn load_step_inner(
    base: &Path,
    step: ExecutionStep,
    number: usize,
) -> Result<Vec<Vec<u32>>, String> {
    if hex(&Sha256::digest(APPROVAL.as_bytes())) != APPROVAL_SHA256.trim() {
        return Err("embedded carried approval integrity".into());
    }
    let approval: Value =
        serde_json::from_str(APPROVAL).map_err(|e| format!("embedded approval JSON: {e}"))?;
    let fixture = base
        .file_name()
        .and_then(|v| v.to_str())
        .ok_or("public fixture directory name")?;
    if !matches!(fixture, "ordinary" | "repeated-token") {
        return Err(format!(
            "unsupported public fixture {fixture:?}; expected ordinary or repeated-token"
        ));
    }
    let expected = &approval["fixtures"][fixture]["steps"][number - 1];
    if expected["step"].as_u64() != Some(number as u64) {
        return Err("approval step inventory".into());
    }
    let specs = tiny::role_specs();
    if specs.len() != 35 {
        return Err(format!(
            "role inventory: expected 35, observed {}",
            specs.len()
        ));
    }
    let mut roles = specs
        .iter()
        .map(|s| (s.role, vec![None; s.words]))
        .collect::<HashMap<_, _>>();
    let root = base.join("repetition-00").join(format!("step-{number}"));
    capture(
        &root.join("inputs"),
        expected,
        "input",
        tiny::initial_bindings(),
        &mut roles,
    )?;
    let mut unchecked = capture(
        &root.join("outputs"),
        expected,
        "output",
        tiny::return_bindings(),
        &mut roles,
    )?;
    let recipe = model::recipe_for(step)
        .map_err(|e| format!("stage=numerical-recipe construction: {e:?}"))?;
    let mut inputs = vec![0; model::INPUT_WORDS];
    for (role, ids) in &recipe.inputs.groups {
        let words = roles
            .get(role)
            .ok_or_else(|| format!("source role {role:?} missing"))?;
        if ids.len() != words.len() {
            return Err(format!(
                "source role {role:?} shape: {} nodes, {} words",
                ids.len(),
                words.len()
            ));
        }
        for (index, (&id, &word)) in ids.iter().zip(words).enumerate() {
            *inputs.get_mut(id).ok_or_else(|| {
                format!("source role {role:?} word={index} node={id} outside graph inputs")
            })? = word.ok_or_else(|| {
                format!("source role {role:?} word={index} has no native capture")
            })?;
        }
    }
    let values = recipe
        .graph
        .eval(&inputs)
        .map_err(|e| format!("stage=numerical-recipe evaluation: {e:?}"))?;
    for (role, ids) in &recipe.outputs {
        let cells = roles
            .get_mut(role)
            .ok_or_else(|| format!("output role {role:?} missing"))?;
        if cells.len() != ids.len() {
            return Err(format!(
                "output role {role:?} shape: {} captured words, {} graph nodes",
                cells.len(),
                ids.len()
            ));
        }
        for (index, (cell, &id)) in cells.iter_mut().zip(ids).enumerate() {
            let value = *values
                .get(id)
                .ok_or_else(|| format!("output role {role:?} word={index} node={id} missing"))?;
            match *cell {
                Some(captured) if captured == value => (),
                Some(captured) => {
                    return Err(format!(
                        "stage={} role={role:?} word={index} node={id}: captured=0x{captured:08x}, recipe=0x{value:08x}",
                        stage(*role)
                    ));
                }
                None if matches!(
                    role,
                    Role::Labels | Role::GradientNorm | Role::ClippedGradients
                ) =>
                {
                    *cell = Some(value)
                }
                None => {
                    return Err(format!(
                        "stage={} role={role:?} word={index}: missing captured native output",
                        stage(*role)
                    ));
                }
            }
        }
        unchecked.remove(role);
    }
    let key = roles
        .get(&Role::InitialTrainingKey)
        .ok_or("initial key role missing")?;
    let key = key
        .iter()
        .copied()
        .collect::<Option<Vec<_>>>()
        .ok_or("initial key words missing")?;
    let key: [u32; 2] = key.try_into().map_err(|_| "initial key shape")?;
    let expected_key = integer_inputs::next_training_key(key);
    let returned = roles
        .get(&Role::NextTrainingKey)
        .ok_or("next key role missing")?;
    if returned.len() != 2 {
        return Err("next key shape".into());
    }
    for (index, (&captured, expected)) in returned.iter().zip(expected_key).enumerate() {
        if captured != Some(expected) {
            return Err(format!(
                "stage=TrainingKeySplit role=NextTrainingKey word={index}: captured={captured:?}, recipe=0x{expected:08x}"
            ));
        }
    }
    unchecked.remove(&Role::NextTrainingKey);
    if !unchecked.is_empty() {
        return Err(format!(
            "captured output roles were not checked: {unchecked:?}"
        ));
    }
    specs
        .iter()
        .map(|spec| {
            roles[&spec.role]
                .iter()
                .enumerate()
                .map(|(index, &v)| {
                    v.ok_or_else(|| {
                        format!(
                            "role={:?} word={index}: missing native role word",
                            spec.role
                        )
                    })
                })
                .collect()
        })
        .collect()
}
