//! Public-contract regression tests only. The roots below are synthetic, distinct
//! metadata values: they are not commitments or proofs of transformer arithmetic.
//! Reservations cover logical external roots, not the pending full proof census.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use zkml_reduction::private_training::tiny_transformer::{
    self as tiny, Binding, BindingValue, Role, Stage, View,
};
use zkml_verifier::{private_training::Root, tiny_transformer as wire};

const PROFILE: &[u8] =
    include_bytes!("fixtures/tiny_transformer/cpu_reference.json");
const PARAMETERS: &str = include_str!("fixtures/tiny_transformer/parameters.json");
const INITIAL_LAYOUT: &str = include_str!("fixtures/tiny_transformer/initial_layout.json");
const OUTPUT_LAYOUT: &str = include_str!("fixtures/tiny_transformer/output_layout.json");
const FLAT: &str = "[<flat index 0>]";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn statement() -> tiny::Statement {
    // Valid statement metadata, with no corresponding PCS openings or arithmetic.
    let boundaries = wire::role_specs()
        .into_iter()
        .enumerate()
        .map(|(index, spec)| wire::Boundary {
            role: spec.role,
            encoding: spec.encoding,
            words: spec.words,
            root: Root {
                variables: wire::MIN_VARIABLES,
                hide: true,
                root: [index as u8 + 1; 32],
            },
        })
        .collect();
    tiny::Statement::new(
        tiny::NATIVE_ARTIFACTS_DIGEST,
        tiny::plan_digest(),
        [0x51; 32],
        boundaries,
    )
    .unwrap()
}

#[test]
fn native_pcs_adapter_preserves_roles_and_rejects_aliases_or_missing_roots() {
    use zkml_reduction::{adamw_native_private_pcs as pcs, hash_pcs::LigeroCommitment};
    let expected = statement();
    let roots: Vec<_> = expected
        .boundaries
        .iter()
        .map(|b| pcs::Root {
            variables: b.root.variables,
            commitment: LigeroCommitment::with_hiding(b.root.root, b.root.hide),
        })
        .collect();
    assert_eq!(
        tiny::statement_with_roots(expected.run, &roots).unwrap(),
        expected
    );
    assert_eq!(
        tiny::statement_with_roots(expected.run, &roots[..34]),
        Err(tiny::Error::Role)
    );
    let mut aliases = roots.clone();
    aliases[1] = aliases[0].clone();
    assert_eq!(
        tiny::statement_with_roots(expected.run, &aliases),
        Err(tiny::Error::Statement)
    );
    let mut nonhiding = roots;
    nonhiding[0].commitment.hide = false;
    assert_eq!(
        tiny::statement_with_roots(expected.run, &nonhiding),
        Err(tiny::Error::Statement)
    );
}

fn fixture(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

fn committed(binding: &Binding) -> View {
    match &binding.value {
        BindingValue::Committed(view) => *view,
        BindingValue::PublicFp32(_) => panic!("expected committed view: {}", binding.path),
    }
}

fn bindings_for_role(bindings: &[Binding], role: Role) -> Vec<&Binding> {
    bindings
        .iter()
        .filter(
            |binding| matches!(&binding.value, BindingValue::Committed(view) if view.role == role),
        )
        .collect()
}

#[test]
fn frozen_profile_and_canonical_native_manifest_match_pinned_evidence() {
    assert_eq!(
        <[u8; 32]>::from(Sha256::digest(PROFILE)),
        wire::PROFILE_DIGEST
    );
    assert_eq!(
        hex(&wire::PROFILE_DIGEST),
        "9d0a95d8745d6f979c4f9825fca8f6ca5cdcca0007853b360ee4f55e0ce3a6b9"
    );
    let digest: [u8; 32] = Sha256::digest(tiny::ARTIFACTS.as_bytes()).into();
    assert_eq!(digest, tiny::NATIVE_ARTIFACTS_DIGEST);
    // Pins every object name and digest, not only the number of native files.
    assert_eq!(
        hex(&digest),
        "30de1ad3dcf047d7256f66ec21d716610464d32b922db44bd82a5b8ffd79cb46"
    );
    let manifest = fixture(tiny::ARTIFACTS);
    assert_eq!(
        manifest["schema"],
        "tiny-transformer-canonical-native-artifacts-v1"
    );
    assert_eq!(
        manifest["public_reference_profile_sha256"],
        hex(&wire::PROFILE_DIGEST)
    );
    assert_eq!(
        manifest["canonical_hlo_sha256"],
        hex(&wire::OPTIMIZED_HLO_DIGEST)
    );
    assert_eq!(
        manifest["jaxpr_sha256"],
        "a20fd8be38032bfe2fca63f02207ad8eec63a72f88c411a62851336f92fd2829"
    );
    assert_eq!(
        manifest["stablehlo_sha256"],
        "2763e260d91d9202da833b9fbbabe7b5e0056ca558a2695f8e1dd1afbd922148"
    );
    let objects = manifest["native_object_sha256"].as_object().unwrap();
    assert_eq!(objects.len(), 236);
    for (name, digest) in objects {
        assert!(name.starts_with("module_0134.jit_step.obj-file."));
        assert!(name.ends_with(".o") && !name.contains('/'));
        let digest = digest.as_str().unwrap();
        assert_eq!(digest.len(), 64);
        assert!(
            digest
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        );
    }
    let mut canonical = serde_json::to_vec(&manifest).unwrap();
    canonical.push(b'\n');
    assert_eq!(canonical, tiny::ARTIFACTS.as_bytes());
}

#[test]
fn parameters_match_all_native_names_axes_shapes_and_decay_choices() {
    let expected = fixture(PARAMETERS);
    let expected = expected.as_array().unwrap();
    let parameters = tiny::parameters();
    assert_eq!(parameters.len(), 12);
    assert_eq!(parameters.len(), expected.len());
    let mut offset = 0;
    let mut decayed = 0;
    let mut undecayed = 0;
    let mut names = HashSet::new();
    for (parameter, row) in parameters.iter().zip(expected) {
        assert!(names.insert(parameter.path));
        assert_eq!(parameter.path, row["path"].as_str().unwrap());
        assert_eq!(row["dtype"], "float32");
        let axes = parameter
            .axes
            .iter()
            .map(|(name, size)| json!({"name":name,"size":size}))
            .collect::<Vec<_>>();
        assert_eq!(json!(axes), row["axes"]);
        assert_eq!(
            json!(
                parameter
                    .axes
                    .iter()
                    .map(|(_, size)| *size)
                    .collect::<Vec<_>>()
            ),
            row["shape"]
        );
        assert_eq!(parameter.words, row["scalars"].as_u64().unwrap() as usize);
        assert_eq!(
            parameter.words,
            parameter
                .axes
                .iter()
                .map(|(_, size)| size)
                .product::<usize>()
        );
        assert_eq!(
            parameter.weight_decay,
            row["weight_decay"].as_bool().unwrap()
        );
        assert_eq!(parameter.offset, offset);
        offset += parameter.words;
        if parameter.weight_decay {
            decayed += parameter.words;
        } else {
            undecayed += parameter.words;
        }
    }
    assert_eq!((offset, decayed, undecayed), (792, 704, 88));
}

fn assert_layout(bindings: &[Binding], text: &str, count: usize) {
    let layout = fixture(text);
    let expected = layout["leaves"].as_array().unwrap();
    assert_eq!(bindings.len(), count);
    assert_eq!(expected.len(), count);
    let expected = expected
        .iter()
        .map(|row| (row["path"].as_str().unwrap(), row))
        .collect::<HashMap<_, _>>();
    assert_eq!(expected.len(), count);
    let mut seen = HashSet::new();
    for binding in bindings {
        assert!(
            seen.insert(binding.path.as_str()),
            "duplicate native path {}",
            binding.path
        );
        let row = expected
            .get(binding.path.as_str())
            .unwrap_or_else(|| panic!("unrecognized native path {}", binding.path));
        assert_eq!(
            binding.dtype,
            row["dtype"].as_str().unwrap(),
            "{}",
            binding.path
        );
        assert_eq!(json!(binding.shape), row["shape"], "{}", binding.path);
        let words = binding.shape.iter().product::<usize>();
        match &binding.value {
            BindingValue::Committed(view) => {
                assert_eq!(view.validate(), Ok(()), "{}", binding.path);
                assert_eq!(view.words, words, "{}", binding.path);
            }
            BindingValue::PublicFp32(values) => {
                assert_eq!(binding.path, format!("[2].loss_weight{FLAT}"));
                assert_eq!(values, &[0x3f80_0000, 0x3f80_0000, 0x3f80_0000, 0]);
                assert_eq!(values.len(), words);
            }
        }
    }
    assert_eq!(seen.len(), expected.len());
}

#[test]
fn native_input_and_all_six_returned_objects_have_exact_leaf_layouts() {
    assert_layout(&tiny::initial_bindings(), INITIAL_LAYOUT, 91);
    assert_layout(&tiny::return_bindings(), OUTPUT_LAYOUT, 162);
    for (text, prefixes, expected_count) in [
        (
            INITIAL_LAYOUT,
            vec!["[0]", "[1].inner_state[1].mu", "[1].inner_state[1].nu"],
            38,
        ),
        (
            OUTPUT_LAYOUT,
            vec![
                "[1]",
                "[2]",
                "[3].inner_state[1].mu",
                "[3].inner_state[1].nu",
                "[4]",
            ],
            60,
        ),
    ] {
        let layout = fixture(text);
        let named = layout["named_axes"].as_array().unwrap();
        assert_eq!(named.len(), expected_count);
        for prefix in prefixes {
            for parameter in tiny::parameters() {
                let path = format!("{prefix}{}", parameter.path);
                let matches = named
                    .iter()
                    .filter(|row| row["path"] == path)
                    .collect::<Vec<_>>();
                assert_eq!(matches.len(), 1, "{path}");
                let expected_axes = parameter
                    .axes
                    .iter()
                    .map(|(name, size)| json!({"name":name,"size":size}))
                    .collect::<Vec<_>>();
                assert_eq!(matches[0]["axes"], json!(expected_axes), "{path}");
                assert_eq!(
                    matches[0]["shape"],
                    json!(parameter.axes.iter().map(|(_, n)| *n).collect::<Vec<_>>()),
                    "{path}"
                );
                assert_eq!(matches[0]["dtype"], "float32");
            }
        }
    }
}

#[test]
fn only_raw_overwrite_metadata_reuses_committed_views_in_the_return_tree() {
    for bindings in [tiny::initial_bindings(), tiny::return_bindings()] {
        let views = bindings
            .iter()
            .filter_map(|b| match &b.value {
                BindingValue::Committed(v) => Some((b, v)),
                BindingValue::PublicFp32(_) => None,
            })
            .collect::<Vec<_>>();
        for (index, (left, a)) in views.iter().enumerate() {
            for (right, b) in &views[index + 1..] {
                if a.role != b.role
                    || a.offset + a.words <= b.offset
                    || b.offset + b.words <= a.offset
                {
                    continue;
                }
                assert!(
                    matches!(a.role, Role::RawFp8Overwrite(_)),
                    "unexpected alias: {} / {}",
                    left.path,
                    right.path
                );
                assert_eq!(a, b);
                assert!(left.path.starts_with("[1]") && right.path.starts_with("[2]"));
                assert_eq!(&left.path[3..], &right.path[3..]);
            }
        }
    }
    let returned = tiny::return_bindings();
    for module in 0..8 {
        let aliases = bindings_for_role(&returned, Role::RawFp8Overwrite(module));
        assert_eq!(aliases.len(), 12);
        let mut counts = HashMap::new();
        for alias in aliases {
            let view = committed(alias);
            *counts.entry((view.offset, view.words)).or_insert(0) += 1;
        }
        assert_eq!(counts.len(), 6);
        assert!(counts.values().all(|count| *count == 2));
    }
}

#[test]
fn every_fp8_field_and_optimizer_counter_learning_rate_and_key_is_bound() {
    let initial = tiny::initial_bindings();
    let returned = tiny::return_bindings();
    for module in 0..8 {
        for (bindings, role, copies) in [
            (&initial, Role::InitialFp8State(module), 1),
            (&returned, Role::RawFp8Overwrite(module), 2),
        ] {
            let fields = bindings_for_role(bindings, role);
            assert_eq!(fields.len(), copies * 6);
            let mut coverage = vec![0; 3075];
            for field in fields {
                let view = committed(field);
                for word in &mut coverage[view.offset..view.offset + view.words] {
                    *word += 1;
                }
            }
            assert!(
                coverage.into_iter().all(|count| count == copies),
                "module {module:?}"
            );
        }
    }
    for (bindings, counter_role, lr_role, key_role, optimizer_prefix, key_path) in [
        (
            &initial,
            Role::InitialCounters,
            Role::InitialLearningRate,
            Role::InitialTrainingKey,
            "[1]",
            "[3]",
        ),
        (
            &returned,
            Role::NextCounters,
            Role::NextLearningRate,
            Role::NextTrainingKey,
            "[3]",
            "[5]",
        ),
    ] {
        let counters = bindings_for_role(bindings, counter_role);
        assert_eq!(counters.len(), 3);
        for (index, suffix) in [
            ".count",
            ".hyperparams_states['learning_rate'].count",
            ".inner_state[1].count",
        ]
        .into_iter()
        .enumerate()
        {
            let expected = format!("{optimizer_prefix}{suffix}");
            let counter = counters.iter().find(|b| b.path == expected).unwrap();
            assert_eq!(counter.dtype, "int32");
            assert!(counter.shape.is_empty());
            assert_eq!(
                committed(counter),
                View {
                    role: counter_role,
                    offset: index,
                    words: 1
                }
            );
        }
        let learning_rate = bindings_for_role(bindings, lr_role);
        assert_eq!(learning_rate.len(), 1);
        assert_eq!(
            learning_rate[0].path,
            format!("{optimizer_prefix}.hyperparams['learning_rate']")
        );
        assert_eq!(
            committed(learning_rate[0]),
            View {
                role: lr_role,
                offset: 0,
                words: 1
            }
        );
        let keys = bindings_for_role(bindings, key_role);
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0].path, key_path);
        assert_eq!(keys[0].dtype, "uint32");
        assert_eq!(keys[0].shape, vec![2]);
        assert_eq!(
            committed(keys[0]),
            View {
                role: key_role,
                offset: 0,
                words: 2
            }
        );
    }
}

#[test]
fn role_views_reject_empty_overflow_out_of_bounds_and_unknown_modules() {
    for spec in wire::role_specs() {
        assert_eq!(
            View {
                role: spec.role,
                offset: 0,
                words: spec.words
            }
            .validate(),
            Ok(())
        );
        assert_eq!(
            View {
                role: spec.role,
                offset: spec.words - 1,
                words: 1
            }
            .validate(),
            Ok(())
        );
        for (offset, words) in [
            (0, 0),
            (spec.words, 1),
            (0, spec.words + 1),
            (usize::MAX, 2),
        ] {
            assert_eq!(
                View {
                    role: spec.role,
                    offset,
                    words
                }
                .validate(),
                Err(tiny::Error::View)
            );
        }
    }
    for role in [
        Role::InitialFp8State(8),
        Role::RawFp8Overwrite(8),
        Role::InitialFp8State(u8::MAX),
        Role::RawFp8Overwrite(u8::MAX),
    ] {
        assert_eq!(
            View {
                role,
                offset: 0,
                words: 1
            }
            .validate(),
            Err(tiny::Error::Role)
        );
    }
}

#[test]
fn reduction_independently_approves_artifacts_and_the_public_plan() {
    let original = statement();
    assert_eq!(tiny::validate_statement(&original), Ok(()));
    let mut altered = original.clone();
    altered.native_artifacts[0] ^= 1;
    assert_eq!(altered.validate(), Ok(()));
    assert_eq!(
        tiny::validate_statement(&altered),
        Err(tiny::Error::Artifact)
    );
    let mut altered = original.clone();
    altered.plan[0] ^= 1;
    assert_eq!(altered.validate(), Ok(()));
    assert_eq!(tiny::validate_statement(&altered), Err(tiny::Error::Plan));
    let mut altered = original;
    altered.profile[0] ^= 1;
    assert_eq!(
        tiny::validate_statement(&altered),
        Err(tiny::Error::Statement)
    );
}

#[test]
fn independent_expectations_reject_a_changed_run_and_swapped_valid_root_bindings() {
    let expected = statement();
    assert_eq!(tiny::check_expected(&expected, &expected), Ok(()));
    let mut changed_run = expected.clone();
    changed_run.run[0] ^= 1;
    assert_eq!(tiny::validate_statement(&changed_run), Ok(()));
    assert_eq!(
        tiny::check_expected(&changed_run, &expected),
        Err(tiny::Error::Expectation)
    );
    let mut swapped = expected.clone();
    let first = swapped.boundaries[0].root.clone();
    swapped.boundaries[0].root = swapped.boundaries[1].root.clone();
    swapped.boundaries[1].root = first;
    assert_eq!(tiny::validate_statement(&swapped), Ok(()));
    assert_eq!(
        tiny::check_expected(&swapped, &expected),
        Err(tiny::Error::Expectation)
    );
    let mut invalid_expected = expected.clone();
    invalid_expected.plan[0] ^= 1;
    assert_eq!(
        tiny::check_expected(&expected, &invalid_expected),
        Err(tiny::Error::Plan)
    );
}

#[test]
fn stage_context_binds_run_all_root_bindings_and_stage() {
    let original = statement();
    let contexts = tiny::STAGES
        .into_iter()
        .map(|stage| tiny::context(&original, stage).unwrap())
        .collect::<HashSet<_>>();
    assert_eq!(contexts.len(), 6);
    for stage in tiny::STAGES {
        let expected = tiny::context(&original, stage).unwrap();
        assert!(expected.starts_with(tiny::DOMAIN));
        let mut altered = original.clone();
        altered.run[0] ^= 1;
        assert_ne!(tiny::context(&altered, stage).unwrap(), expected);
        for boundary in 0..original.boundaries.len() {
            let mut altered = original.clone();
            altered.boundaries[boundary].root.root = [0xa5; 32];
            assert_eq!(tiny::validate_statement(&altered), Ok(()));
            assert_ne!(tiny::context(&altered, stage).unwrap(), expected);
        }
    }
}

#[test]
fn reservations_are_canonical_external_root_budgets_and_cannot_be_relabelled() {
    let canonical = tiny::reservations();
    assert_eq!(canonical.len(), wire::BOUNDARY_COUNT);
    assert_eq!(tiny::validate_reservations(&canonical), Ok(()));
    for (reservation, spec) in canonical.iter().zip(wire::role_specs()) {
        assert_eq!(reservation.role, spec.role);
        assert_eq!(reservation.reserved_openings, reservation.stages.len());
        assert!((1..=5).contains(&reservation.reserved_openings));
        let stages = tiny::contracts()
            .into_iter()
            .filter(|c| c.inputs.contains(&spec.role) || c.outputs.contains(&spec.role))
            .map(|c| c.stage)
            .collect::<Vec<_>>();
        assert_eq!(reservation.stages, stages);
    }
    let mut excessive = canonical.clone();
    excessive[0].reserved_openings = 6;
    assert_eq!(
        tiny::validate_reservations(&excessive),
        Err(tiny::Error::Reservation)
    );
    let mut relabelled = canonical.clone();
    relabelled[0].role = relabelled[1].role;
    assert_eq!(
        tiny::validate_reservations(&relabelled),
        Err(tiny::Error::Reservation)
    );
    let mut omitted = canonical.clone();
    omitted.pop();
    assert_eq!(
        tiny::validate_reservations(&omitted),
        Err(tiny::Error::Reservation)
    );
    let mut changed_stage = canonical.clone();
    changed_stage[0].stages[0] = Stage::TrainingKeySplit;
    assert_eq!(
        tiny::validate_reservations(&changed_stage),
        Err(tiny::Error::Reservation)
    );
    let mut duplicate = canonical;
    duplicate.push(duplicate[0].clone());
    assert_eq!(
        tiny::validate_reservations(&duplicate),
        Err(tiny::Error::Reservation)
    );
}

#[test]
fn dependency_graph_has_one_producer_per_derived_role_and_no_use_before_production() {
    let initial = tiny::initial_bindings()
        .into_iter()
        .filter_map(|binding| match binding.value {
            BindingValue::Committed(view) => Some(view.role),
            BindingValue::PublicFp32(_) => None,
        })
        .collect::<HashSet<_>>();
    let mut producers = HashMap::new();
    let contracts = tiny::contracts();
    assert_eq!(contracts.len(), 6);
    for (contract, expected_stage) in contracts.iter().zip(tiny::STAGES) {
        assert_eq!(contract.stage, expected_stage);
        assert!(!contract.obligations.is_empty());
        for input in &contract.inputs {
            assert!(
                initial.contains(input) || producers.contains_key(input),
                "input {input:?} used before production by {:?}",
                contract.stage
            );
        }
        for output in &contract.outputs {
            assert!(
                !initial.contains(output),
                "initial role overwritten: {output:?}"
            );
            assert!(
                producers.insert(*output, contract.stage).is_none(),
                "multiple producers for {output:?}"
            );
        }
    }
    for spec in wire::role_specs() {
        assert!(
            initial.contains(&spec.role) || producers.contains_key(&spec.role),
            "unbound role {:?}",
            spec.role
        );
    }
    assert_eq!(producers[&Role::Labels], Stage::TokenBinding);
    assert_eq!(
        producers[&Role::RawParameterGradients],
        Stage::ModelLossBackward
    );
    assert_eq!(producers[&Role::GradientNorm], Stage::GlobalClipping);
    assert_eq!(producers[&Role::ClippedGradients], Stage::GlobalClipping);
    assert_eq!(producers[&Role::UpdatedMasters], Stage::AdamWAndState);
    assert_eq!(producers[&Role::NextTrainingKey], Stage::TrainingKeySplit);
}

#[test]
fn valid_metadata_and_all_six_pending_contracts_cannot_accept_a_complete_proof() {
    let statement = statement();
    assert_eq!(tiny::validate_statement(&statement), Ok(()));
    let bytes = tiny::plan_bytes();
    assert!(bytes.starts_with(tiny::DOMAIN));
    let plan: Value = serde_json::from_slice(&bytes[tiny::DOMAIN.len()..]).unwrap();
    let contracts = plan["contracts"].as_array().unwrap();
    assert_eq!(contracts.len(), 6);
    for contract in contracts {
        assert_eq!(contract["arithmetic_implemented"], false);
    }
    assert_eq!(
        tiny::require_complete_proof(&statement),
        Err(tiny::Error::ArithmeticNotImplemented)
    );
}
