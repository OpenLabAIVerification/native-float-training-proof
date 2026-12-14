//! Statement/approval tests only. Synthetic roots below have valid metadata;
//! these tests do not create commitments, prove hidden values or accept a layer.
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    hash_pcs::LigeroCommitment,
    private_training::{compiled_layer as layer, fp8_conversion as conversion},
};

fn roots() -> [Root; layer::ROLE_COUNT] {
    std::array::from_fn(|index| Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([index as u8 + 1; 32], true),
    })
}
fn statement() -> layer::Statement {
    layer::Statement::new([0x51; 32], roots()).unwrap()
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn typed_statement_has_fixed_shape_roles_encodings_and_strict_round_trip() {
    let st = statement();
    assert_eq!((st.m, st.k, st.n), (8, 32, 16));
    assert_eq!(st.profile, conversion::CPU_PROFILE);
    assert_eq!(st.boundaries.len(), 26);
    assert_eq!(st.relation_plan, layer::relation_plan_digest());
    let bytes = layer::statement_to_bytes(&st);
    assert_eq!(bytes.len(), layer::MAX_STATEMENT_BYTES);
    let parsed = layer::statement_from_bytes(&bytes).unwrap();
    assert_eq!(layer::statement_to_bytes(&parsed), bytes);
    for (index, role) in layer::ROLES.into_iter().enumerate() {
        let spec = layer::role_spec(role);
        assert_eq!(role as usize, index);
        assert_eq!(spec.role, role);
        assert_eq!(st.boundaries[index].encoding, spec.encoding);
        assert_eq!(st.boundaries[index].words, spec.words);
        assert_eq!(spec.shape.iter().product::<usize>(), spec.words);
    }
    assert_eq!(layer::role_spec(layer::Role::MasterFp32).words, 512);
    assert_eq!(layer::role_spec(layer::Role::InputBf16).words, 256);
    assert_eq!(layer::role_spec(layer::Role::OutputBf16).words, 128);
    assert_eq!(
        layer::role_spec(layer::Role::WeightBf16Expanded).encoding,
        layer::Encoding::Bf16ExpandedFp32Bits
    );
}

#[test]
fn metadata_cannot_select_another_profile_shape_plan_role_or_encoding() {
    let original = statement();
    let mut bad = original.clone();
    bad.profile[0] ^= 1;
    assert_eq!(layer::validate_statement(&bad), Err(layer::Error::Profile));
    let mut bad = original.clone();
    bad.m = 4;
    assert_eq!(layer::validate_statement(&bad), Err(layer::Error::Shape));
    let mut bad = original.clone();
    bad.relation_plan[0] ^= 1;
    assert_eq!(layer::validate_statement(&bad), Err(layer::Error::Plan));
    let mut bad = original.clone();
    bad.boundaries.pop();
    assert_eq!(layer::validate_statement(&bad), Err(layer::Error::Boundary));
    let mut bad = original.clone();
    bad.boundaries.swap(0, 1);
    assert_eq!(layer::validate_statement(&bad), Err(layer::Error::Boundary));
    let mut bad = original.clone();
    bad.boundaries[0].encoding = layer::Encoding::Bf16Bits;
    assert_eq!(layer::validate_statement(&bad), Err(layer::Error::Boundary));
    let mut bad = original.clone();
    bad.boundaries[0].words = 511;
    assert_eq!(layer::validate_statement(&bad), Err(layer::Error::Boundary));
    for bad in [bad] {
        assert!(layer::statement_from_bytes(&layer::statement_to_bytes(&bad)).is_err());
    }
}

#[test]
fn every_physical_root_is_hiding_minimum_geometry_and_distinct() {
    let original = statement();
    let mut bad = original.clone();
    bad.boundaries[0].root.commitment.hide = false;
    assert_eq!(layer::validate_statement(&bad), Err(layer::Error::Root));
    let mut bad = original.clone();
    bad.boundaries[0].root.variables += 1;
    assert_eq!(layer::validate_statement(&bad), Err(layer::Error::Root));
    let mut bad = original.clone();
    bad.boundaries[1].root = bad.boundaries[0].root.clone();
    assert_eq!(layer::validate_statement(&bad), Err(layer::Error::Root));
    assert!(layer::statement_from_bytes(&layer::statement_to_bytes(&bad)).is_err());
}

#[test]
fn parser_rejects_bad_tags_lengths_noncanonical_metadata_and_trailing_bytes() {
    let bytes = layer::statement_to_bytes(&statement());
    for length in [0, 1, 7, 8, 135, 136, bytes.len() - 1] {
        assert!(layer::statement_from_bytes(&bytes[..length]).is_err());
    }
    let mut bad = bytes.clone();
    bad[0] ^= 1;
    assert!(layer::statement_from_bytes(&bad).is_err());
    let mut bad = bytes.clone();
    // 8-byte magic + profile/run/plan digests + M/K/N, then count.
    bad[128..136].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(layer::statement_from_bytes(&bad).is_err());
    let mut bad = bytes.clone();
    bad[136] = 255; // first role discriminant
    assert!(layer::statement_from_bytes(&bad).is_err());
    let mut bad = bytes.clone();
    bad[137] = 255; // first encoding discriminant
    assert!(layer::statement_from_bytes(&bad).is_err());
    let mut bad = bytes.clone();
    bad[154] = 2; // first root's canonical boolean
    assert!(layer::statement_from_bytes(&bad).is_err());
    let mut bad = bytes;
    bad.push(0);
    assert!(layer::statement_from_bytes(&bad).is_err());
}

#[test]
fn all_boundary_maps_are_owned_by_the_fixed_plan_and_cover_derived_roles() {
    let contracts = layer::stage_contracts();
    assert_eq!(contracts.len(), layer::STAGE_COUNT);
    let initial: HashSet<_> = [
        layer::Role::MasterFp32,
        layer::Role::InputBf16,
        layer::Role::InitialAdamM,
        layer::Role::InitialAdamV,
        layer::Role::InitialAdamCount,
        layer::Role::InitialScalesFp32,
        layer::Role::InitialHistoriesFp32,
    ]
    .into_iter()
    .collect();
    let mut produced = HashSet::new();
    for (expected, contract) in layer::STAGES.iter().zip(&contracts) {
        assert_eq!(&contract.stage, expected);
        assert!(!contract.obligations.is_empty());
        assert!(!contract.relation_descriptor_id.is_empty());
        for port in contract.inputs.iter().chain(&contract.outputs) {
            assert!(port.view.words > 0);
            assert!(port.view.offset + port.view.words <= layer::role_spec(port.view.role).words);
        }
        for port in &contract.inputs {
            assert!(initial.contains(&port.view.role) || produced.contains(&port.view.role));
        }
        for port in &contract.outputs {
            assert!(
                produced.insert(port.view.role),
                "one canonical producer per derived role"
            );
        }
    }
    for role in layer::ROLES {
        assert!(initial.contains(&role) || produced.contains(&role));
    }
    assert_eq!(initial.len() + produced.len(), layer::ROLE_COUNT);
}

#[test]
fn overwrite_and_persisted_metadata_share_exact_root_views() {
    let bindings = layer::return_bindings();
    for name in ["input", "kernel", "output-gradient"] {
        for kind in ["scale", "history"] {
            let overwrite = format!("overwrite-{name}-{kind}");
            let persisted = format!("persisted-{name}-{kind}");
            let a = bindings.iter().find(|p| p.name == overwrite).unwrap();
            let b = bindings.iter().find(|p| p.name == persisted).unwrap();
            assert_eq!(a.view, b.view);
        }
    }
    assert_eq!(layer::role_spec(layer::Role::OverwriteScalesFp32).words, 3);
    assert_eq!(
        layer::role_spec(layer::Role::OverwriteHistoriesFp32).words,
        3072
    );
}

#[test]
fn public_seed_matches_frozen_bf16_hash_and_independent_e5m2_ties_even() {
    let seed = layer::fixed_seed_bf16();
    let raw = seed
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(
        hex(&Sha256::digest(&raw)),
        "337c951e67a358368b0f6fcf8b0895649fb32bd50ab2ae785b225acda49497f2"
    );
    let codes = layer::fixed_seed_e5m2();
    // Every candidate/value here is an exactly representable binary rational.
    // Exhausting the tiny PUBLIC format is independent of the generator's
    // integer rounding implementation; this creates no private lookup proof.
    for (index, actual) in codes.into_iter().enumerate() {
        let numerator = ((index * 11) % 31) as i32 - 15;
        let magnitude = f64::from(numerator.abs()) / 64.0;
        let mut best = 0u8;
        let mut distance = f64::INFINITY;
        for code in 0u8..=0x7b {
            let exponent = i32::from((code >> 2) & 31);
            let fraction = f64::from(code & 3);
            let value = if exponent == 0 {
                fraction * 2.0f64.powi(-16)
            } else {
                (1.0 + fraction / 4.0) * 2.0f64.powi(exponent - 15)
            };
            let candidate = (value - magnitude).abs();
            if candidate < distance || (candidate == distance && code & 1 == 0 && best & 1 != 0) {
                distance = candidate;
                best = code;
            }
        }
        assert_eq!(actual, best | if numerator < 0 { 0x80 } else { 0 });
    }
    assert_eq!(layer::fixed_seed_e5m2()[0], 0xb4); // -15/64 ties to -1/4.
}

#[test]
fn layer_context_binds_every_root_and_distinguishes_stage_and_run() {
    let original = statement();
    let first = layer::statement_digest(&original).unwrap();
    let contexts = layer::STAGES.map(|stage| layer::stage_context(&original, stage).unwrap());
    assert_eq!(
        contexts.into_iter().collect::<HashSet<_>>().len(),
        layer::STAGE_COUNT
    );
    for index in 0..layer::ROLE_COUNT {
        let mut bad = original.clone();
        bad.boundaries[index].root.commitment.root = [index as u8 + 101; 32];
        assert_ne!(layer::statement_digest(&bad).unwrap(), first);
        assert_ne!(
            layer::stage_context(&bad, layer::Stage::MasterConversion).unwrap(),
            layer::stage_context(&original, layer::Stage::MasterConversion).unwrap()
        );
    }
    let mut other_run = original.clone();
    other_run.run[0] ^= 1;
    assert_ne!(layer::statement_digest(&other_run).unwrap(), first);
}

#[test]
fn full_conversion_extracts_exact_roots_but_does_not_bind_unrelated_layer_roots() {
    let original = statement();
    let conversion = layer::master_conversion_statement(&original).unwrap();
    conversion.validate_full_tensor().unwrap();
    assert_eq!(conversion.scope.profile, original.profile);
    assert_eq!(conversion.scope.run, original.run);
    assert_eq!(
        (conversion.scope.first_coordinate, conversion.scope.count),
        (0, 512)
    );
    for (index, role) in [
        layer::Role::MasterFp32,
        layer::Role::WeightBf16Expanded,
        layer::Role::WeightE4m3fn,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            conversion.roots[index].commitment.root,
            layer::root(&original, role).unwrap().commitment.root
        );
    }
    let mut changed = original.clone();
    changed.boundaries[layer::Role::OutputBf16 as usize]
        .root
        .commitment
        .root = [0xee; 32];
    // Honest explicit limit: the existing conversion context binds its three
    // roots, profile and run, not the future whole-layer envelope context.
    assert_eq!(
        layer::implemented_conversion_context(&original).unwrap(),
        layer::implemented_conversion_context(&changed).unwrap()
    );
    assert_ne!(
        layer::stage_context(&original, layer::Stage::MasterConversion).unwrap(),
        layer::stage_context(&changed, layer::Stage::MasterConversion).unwrap()
    );
}

#[test]
fn valid_metadata_cannot_be_accepted_as_a_complete_layer_proof() {
    let st = statement();
    layer::validate_statement(&st).unwrap();
    assert_eq!(
        layer::verify_full_layer(&st),
        Err(layer::Error::ProofBundleRequired)
    );
    for contract in layer::stage_contracts() {
        if contract.stage == layer::Stage::MasterConversion {
            assert_eq!(
                contract.arithmetic_verifier,
                layer::ArithmeticVerifier::FullMasterConversion
            );
        } else if contract.stage == layer::Stage::FreshDomainAndComputeState {
            assert_eq!(
                contract.arithmetic_verifier,
                layer::ArithmeticVerifier::FreshDomainAndComputeState
            );
            assert!(
                layer::arithmetic_program_digest(contract.stage)
                    .unwrap()
                    .is_some()
            );
        } else if contract.stage == layer::Stage::InputAndSeedQuantization {
            assert_eq!(
                contract.arithmetic_verifier,
                layer::ArithmeticVerifier::InputQuantization
            );
            assert!(
                layer::arithmetic_program_digest(contract.stage)
                    .unwrap()
                    .is_some()
            );
        } else if contract.stage == layer::Stage::ForwardDot {
            assert_eq!(
                contract.arithmetic_verifier,
                layer::ArithmeticVerifier::ForwardDot
            );
            assert!(
                layer::arithmetic_program_digest(contract.stage)
                    .unwrap()
                    .is_some()
            );
        } else if contract.stage == layer::Stage::SyntheticLoss {
            assert_eq!(
                contract.arithmetic_verifier,
                layer::ArithmeticVerifier::SyntheticLoss
            );
            assert!(
                layer::arithmetic_program_digest(contract.stage)
                    .unwrap()
                    .is_some()
            );
        } else if contract.stage == layer::Stage::CustomBackward {
            assert_eq!(
                contract.arithmetic_verifier,
                layer::ArithmeticVerifier::CustomBackward
            );
            assert!(
                layer::arithmetic_program_digest(contract.stage)
                    .unwrap()
                    .is_some()
            );
        } else if contract.stage == layer::Stage::ClippingAndAdamW {
            assert_eq!(
                contract.arithmetic_verifier,
                layer::ArithmeticVerifier::ClippingAndAdamWBundle
            );
            assert_eq!(
                layer::arithmetic_program_digest(contract.stage).unwrap(),
                None
            );
        } else {
            assert_eq!(contract.stage, layer::Stage::QuantizationStateOverwrite);
            assert_eq!(
                contract.arithmetic_verifier,
                layer::ArithmeticVerifier::QuantizationStateOverwrite
            );
            assert!(
                layer::arithmetic_program_digest(contract.stage)
                    .unwrap()
                    .is_some()
            );
        }
    }
    let fresh = layer::stage_contract(layer::Stage::FreshDomainAndComputeState);
    assert!(fresh.obligations.contains("witness equations"));
    assert!(fresh.obligations.contains("every initial m/v word"));
    let optimizer = layer::stage_contract(layer::Stage::ClippingAndAdamW);
    assert!(optimizer.obligations.contains("FMA"));
    assert!(optimizer.obligations.contains("flush-to-signed-zero"));
    assert!(
        optimizer
            .obligations
            .contains("not Add(master,rounded update)")
    );
}
