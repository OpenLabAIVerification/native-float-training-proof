//! Arithmetic mutation tests for native tiny792 input components; no proof jobs.
use ark_ff::One;
use input::Component::*;
use std::collections::HashSet;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    goldilocks::Goldilocks as B,
    hash_pcs::LigeroCommitment,
    private_training::{tiny_transformer as tiny, tiny_transformer_inputs as input},
};

fn statement() -> tiny::Statement {
    let roots = (0..35)
        .map(|index| Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([index + 1; 32], true),
        })
        .collect::<Vec<_>>();
    tiny::statement_with_roots([0x93; 32], &roots).unwrap()
}
fn fresh_fp8() -> Vec<u32> {
    let mut words = vec![0; input::FP8_STATE_WORDS];
    words[..3].fill(input::FP32_ONE);
    words
}
fn assert_wire_mutations(compiled: &input::Compiled, wires: impl IntoIterator<Item = usize>) {
    for wire in wires {
        let mut bad = compiled.circuit.clone();
        bad.witness[wire] += B::one();
        assert!(bad.check().is_err(), "unbound wire {wire}");
    }
}

#[test]
fn ordinary_repeated_and_all_vocabulary_ids_have_the_same_approved_program() {
    let (program, groups) = input::approved(TokenBinding).unwrap();
    for base in [[0, 1, 2, 3], [1, 1, 3, 1], [0, 7, 0, 7]] {
        for position in 0..4 {
            for id in 0..8 {
                let mut tokens = base;
                tokens[position] = id;
                let labels = std::array::from_fn::<_, 4, _>(|i| tokens[(i + 1) % 4]);
                let compiled = input::compile(TokenBinding, &[&tokens, &labels]).unwrap();
                compiled.circuit.check().unwrap();
                assert_eq!(compiled.circuit.program, program);
                assert_eq!(compiled.groups, groups);
                for (values, (_, wires)) in [&tokens, &labels].into_iter().zip(&groups) {
                    assert_eq!(wires.len(), 4);
                    for (&word, &wire) in values.iter().zip(wires) {
                        assert_eq!(compiled.circuit.witness[wire], B::from(word));
                    }
                }
            }
        }
    }
    let compiled = input::compile(TokenBinding, &[&[1, 1, 3, 1], &[1, 3, 1, 1]]).unwrap();
    assert_wire_mutations(&compiled, 0..compiled.circuit.witness.len());
}

#[test]
fn signed_negative_and_out_of_vocabulary_tokens_and_every_wrong_label_are_rejected() {
    let tokens = [0, 1, 2, 3];
    let labels = [1, 2, 3, 0];
    for position in 0..4 {
        for wrong in [8, 255, 0x8000_0000, u32::MAX] {
            let mut invalid = tokens;
            invalid[position] = wrong;
            let shifted = std::array::from_fn::<_, 4, _>(|i| invalid[(i + 1) % 4]);
            assert!(matches!(
                input::compile(TokenBinding, &[&invalid, &shifted]),
                Err(input::Error::Circuit)
            ));
        }
        let mut invalid = labels;
        invalid[position] = (invalid[position] + 1) % 8;
        assert!(matches!(
            input::compile(TokenBinding, &[&tokens, &invalid]),
            Err(input::Error::Circuit)
        ));
    }
    // Masking the final CE position does not permit a fabricated fourth label.
    assert!(input::compile(TokenBinding, &[&tokens, &[1, 2, 3, 7]]).is_err());
}

#[test]
fn all_792_moments_three_counters_and_exact_native_learning_rate_are_constrained() {
    assert_eq!(input::LEARNING_RATE_BITS, (0.0006f32).to_bits());
    let zeros = vec![0; 792];
    let compiled = input::compile(
        FreshOptimizer,
        &[&zeros, &zeros, &[0; 3], &[input::LEARNING_RATE_BITS]],
    )
    .unwrap();
    let (program, groups) = input::approved(FreshOptimizer).unwrap();
    assert_eq!(compiled.circuit.program, program);
    assert_eq!(compiled.groups, groups);
    assert_eq!(
        groups.iter().map(|g| g.1.len()).collect::<Vec<_>>(),
        [792, 792, 3, 1]
    );
    assert_wire_mutations(
        &compiled,
        groups.iter().flat_map(|group| group.1.iter().copied()),
    );
    for role in 0..4 {
        let mut words = vec![
            zeros.clone(),
            zeros.clone(),
            vec![0; 3],
            vec![input::LEARNING_RATE_BITS],
        ];
        // Negative zero must fail too: raw fresh state means positive zero.
        words[role][0] = if role == 3 {
            input::LEARNING_RATE_BITS + 1
        } else {
            0x8000_0000
        };
        let refs = words.iter().map(Vec::as_slice).collect::<Vec<_>>();
        assert!(matches!(
            input::compile(FreshOptimizer, &refs),
            Err(input::Error::Circuit)
        ));
    }
}

#[test]
fn each_module_binds_three_unit_scales_and_every_history_word_in_native_packed_order() {
    let values = fresh_fp8();
    let mut all_roles = HashSet::new();
    for module in 0..8 {
        let component = FreshFp8(module);
        let compiled = input::compile(component, &[&values]).unwrap();
        assert_eq!(
            input::expected_roles(component).unwrap(),
            [tiny::Role::InitialFp8State(module)]
        );
        assert!(all_roles.insert(compiled.groups[0].0.clone()));
        let (program, groups) = input::approved(component).unwrap();
        assert_eq!(program, compiled.circuit.program);
        assert_eq!(groups, compiled.groups);
        assert_eq!(groups[0].1.len(), 3075);
        for (&word, &wire) in values.iter().zip(&groups[0].1) {
            assert_eq!(compiled.circuit.witness[wire], B::from(word));
        }
        // Every scale, all history starts/ends, and the final packed word.
        assert_wire_mutations(
            &compiled,
            [0, 1, 2, 3, 1026, 1027, 2050, 2051, 3074].map(|i| groups[0].1[i]),
        );
        if module == 0 {
            assert_wire_mutations(&compiled, groups[0].1.iter().copied());
        }
        for index in [0, 1, 2, 3, 1026, 1027, 2050, 2051, 3074] {
            let mut bad = values.clone();
            bad[index] ^= 1;
            assert!(matches!(
                input::compile(component, &[&bad]),
                Err(input::Error::Circuit)
            ));
        }
    }
}

#[test]
fn shapes_and_component_ids_cannot_select_an_alternative_relation() {
    for invalid in [FreshFp8(8), FreshFp8(u8::MAX)] {
        assert_eq!(input::expected_roles(invalid), Err(input::Error::Component));
        assert!(input::approved(invalid).is_err());
        assert!(input::compile(invalid, &[]).is_err());
        assert!(input::context(&statement(), invalid).is_err());
    }
    for words in [
        vec![],
        vec![&[0u32; 4][..]],
        vec![&[0u32; 3][..], &[0u32; 4][..]],
    ] {
        assert!(matches!(
            input::compile(TokenBinding, &words),
            Err(input::Error::Shape)
        ));
    }
    assert!(matches!(
        input::compile(FreshFp8(0), &[&[0; 3074]]),
        Err(input::Error::Shape)
    ));
    assert!(matches!(
        input::compile(
            FreshOptimizer,
            &[&[0; 791], &[0; 792], &[0; 3], &[input::LEARNING_RATE_BITS]]
        ),
        Err(input::Error::Shape)
    ));
}

#[test]
fn contexts_bind_the_frozen_native_profile_entire_expected_statement_and_component() {
    let expected = statement();
    let contexts = input::COMPONENTS
        .into_iter()
        .map(|component| input::context(&expected, component).unwrap())
        .collect::<HashSet<_>>();
    assert_eq!(contexts.len(), input::COMPONENTS.len());
    for component in input::COMPONENTS {
        let context = input::context(&expected, component).unwrap();
        assert!(context.starts_with(input::DOMAIN));
        assert!(context.len() <= pcs::MAX_CONTEXT);
        assert_eq!(
            input::targets(&expected, component).unwrap().len(),
            input::expected_roles(component).unwrap().len()
        );
        let mut altered = expected.clone();
        altered.run[0] ^= 1;
        assert_ne!(input::context(&altered, component).unwrap(), context);
        for index in 0..35 {
            let mut altered = expected.clone();
            altered.boundaries[index].root.root = [0xa5; 32];
            assert_ne!(input::context(&altered, component).unwrap(), context);
        }
        let mut altered = expected.clone();
        altered.profile[0] ^= 1;
        assert!(input::context(&altered, component).is_err());
        assert!(input::targets(&altered, component).is_err());
    }
    assert_eq!(
        tiny::require_complete_proof(&expected),
        Err(tiny::Error::ArithmeticNotImplemented)
    );
}

#[test]
fn native_threefry_split_matches_the_saved_second_key_and_constrains_bit_operations() {
    // Independently captured CPU output, not a constant in the relation.
    assert_eq!(
        input::next_training_key([0, 20_261_115]),
        [4_075_295_987, 4_037_057_060]
    );
    let (program, groups) = input::approved(TrainingKeySplit).unwrap();
    for key in [
        [0, 0],
        [0, 20_261_115],
        [u32::MAX, u32::MAX],
        [1, 0],
        [0x8000_0000, 0x7fff_ffff],
        [0x1234_5678, 0x9abc_def0],
    ] {
        let output = input::next_training_key(key);
        let compiled = input::compile(TrainingKeySplit, &[&key, &output]).unwrap();
        assert_eq!(compiled.circuit.program, program);
        assert_eq!(compiled.groups, groups);
        assert_eq!(
            groups.iter().map(|group| group.1.len()).collect::<Vec<_>>(),
            [2, 2]
        );
        for word in 0..2 {
            let mut altered = output;
            altered[word] ^= 1;
            assert!(matches!(
                input::compile(TrainingKeySplit, &[&key, &altered]),
                Err(input::Error::Circuit)
            ));
        }
        // Exercise carries, range bits, XOR products and affine intermediates,
        // including a nonboolean bit perturbation and both external endpoints.
        assert_wire_mutations(
            &compiled,
            (0..compiled.circuit.witness.len())
                .step_by(31)
                .chain(groups.iter().flat_map(|group| group.1.iter().copied())),
        );
    }
}

#[test]
#[ignore = "captured native fixture; set TINY_TRANSFORMER_NATIVE_FIXTURE to its run directory"]
fn saved_native_initial_words_satisfy_every_approved_input_component() {
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use std::fs;
    use std::path::PathBuf;
    let root = PathBuf::from(
        std::env::var_os("TINY_TRANSFORMER_NATIVE_FIXTURE").expect("fixture directory required"),
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("initial/tree.json")).unwrap()).unwrap();
    assert_eq!(manifest["byte_order"], "little");
    let leaves = manifest["leaves"].as_array().unwrap();
    let wanted = input::DIAGNOSTIC_COMPONENTS
        .into_iter()
        .flat_map(|component| input::expected_roles(component).unwrap())
        .filter(|&role| role != tiny::Role::Labels && role != tiny::Role::NextTrainingKey)
        .collect::<HashSet<_>>();
    let mut values = HashMap::new();
    let mut coverage = HashMap::new();
    for spec in tiny::role_specs()
        .into_iter()
        .filter(|spec| wanted.contains(&spec.role))
    {
        values.insert(spec.role, vec![0; spec.words]);
        coverage.insert(spec.role, vec![false; spec.words]);
    }
    for binding in tiny::initial_bindings() {
        let tiny::BindingValue::Committed(view) = binding.value else {
            continue;
        };
        if !wanted.contains(&view.role) {
            continue;
        }
        let matches = leaves
            .iter()
            .filter(|row| row["path"] == binding.path)
            .collect::<Vec<_>>();
        assert_eq!(matches.len(), 1, "{}", binding.path);
        let row = matches[0];
        assert_eq!(row["dtype"], binding.dtype);
        assert_eq!(row["shape"], serde_json::json!(binding.shape));
        let bytes = fs::read(root.join("initial").join(row["file"].as_str().unwrap())).unwrap();
        assert_eq!(bytes.len(), 4 * view.words);
        let digest = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(row["sha256"], digest);
        let words = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>();
        let target = values.get_mut(&view.role).unwrap();
        let seen = coverage.get_mut(&view.role).unwrap();
        for index in 0..view.words {
            assert!(!seen[view.offset + index]);
            seen[view.offset + index] = true;
            target[view.offset + index] = words[index];
        }
    }
    assert!(coverage.values().all(|seen| seen.iter().all(|&v| v)));
    let tokens = &values[&tiny::Role::Tokens];
    let labels = (0..4).map(|i| tokens[(i + 1) % 4]).collect();
    values.insert(tiny::Role::Labels, labels);
    let returned: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("repetition-00/outputs.json")).unwrap())
            .unwrap();
    let key = returned["leaves"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["path"] == "[5]")
        .unwrap();
    assert_eq!(key["dtype"], "uint32");
    assert_eq!(key["shape"], serde_json::json!([2]));
    let bytes = fs::read(
        root.join("repetition-00")
            .join(key["file"].as_str().unwrap()),
    )
    .unwrap();
    assert_eq!(bytes.len(), 8);
    assert_eq!(
        key["sha256"],
        Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let words = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect::<Vec<_>>();
    values.insert(tiny::Role::NextTrainingKey, words);
    for component in input::DIAGNOSTIC_COMPONENTS {
        let roles = input::expected_roles(component).unwrap();
        let words = roles
            .iter()
            .map(|role| values[role].as_slice())
            .collect::<Vec<_>>();
        let compiled = input::compile(component, &words).unwrap();
        assert_eq!(
            compiled.circuit.program,
            input::approved(component).unwrap().0
        );
        compiled.circuit.check().unwrap();
    }
}
