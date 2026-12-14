//! Synthetic roots exercise metadata admissibility only. These are not native
//! commitments, arithmetic proofs, opening proofs, or evidence of training.
use zkml_verifier::private_training::Root;
use zkml_verifier::tiny_transformer::{
    self as tt, Architecture, Boundary, Disclosure, Encoding, Error, Role, SecurityPolicy,
    Statement,
};

fn statement() -> Statement {
    let boundaries = tt::role_specs()
        .into_iter()
        .enumerate()
        .map(|(index, spec)| {
            let mut digest = [0u8; 32];
            digest[..8].copy_from_slice(&((index + 1) as u64).to_le_bytes());
            Boundary {
                role: spec.role,
                encoding: spec.encoding,
                words: spec.words,
                root: Root {
                    variables: tt::MIN_VARIABLES,
                    hide: true,
                    root: digest,
                },
            }
        })
        .collect();
    Statement::new([91; 32], [92; 32], [93; 32], boundaries).unwrap()
}
fn rejects(value: &Statement) {
    assert_eq!(value.validate(), Err(Error::NonCanonical));
    assert!(Statement::from_bytes(&value.to_bytes()).is_err());
}
const ARCH_OFFSET: usize = 8 + 5 * 32;
const SECURITY_OFFSET: usize = ARCH_OFFSET + 10 * 8 + 2;
const DISCLOSURE_OFFSET: usize = SECURITY_OFFSET + 3 * 8;
const COUNT_OFFSET: usize = DISCLOSURE_OFFSET + 1;
const BOUNDARY_OFFSET: usize = COUNT_OFFSET + 8;
const BOUNDARY_BYTES: usize = 52;

#[test]
fn fixed_roles_cover_native_boundary_and_three_internal_joins() {
    let specs = tt::role_specs();
    assert_eq!(specs.len(), 35);
    assert_eq!(specs[0].role, Role::Tokens);
    assert_eq!(specs[0].encoding, Encoding::I32Bits);
    assert_eq!(specs[0].words, 4);
    assert_eq!(specs[6].role, Role::InitialTrainingKey);
    assert_eq!(specs[6].encoding, Encoding::U32Bits);
    for module in 0..8 {
        assert_eq!(specs[7 + module].role, Role::InitialFp8State(module as u8));
        assert_eq!(specs[17 + module].role, Role::RawFp8Overwrite(module as u8));
        assert_eq!(specs[7 + module].words, 3075);
        assert_eq!(specs[17 + module].words, 3075);
    }
    assert_eq!(specs[32].role, Role::Labels);
    assert_eq!(specs[33].role, Role::GradientNorm);
    assert_eq!(specs[34].role, Role::ClippedGradients);
    assert_eq!(
        specs
            .iter()
            .map(|s| s.role)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        35
    );
}
#[test]
fn canonical_metadata_round_trips_without_claiming_a_proof() {
    let value = statement();
    assert_eq!(value.validate(), Ok(()));
    assert_eq!(value.architecture, Architecture::default());
    assert_eq!(value.security, SecurityPolicy::default());
    assert_eq!(value.disclosure, Disclosure::DevelopmentFixture);
    let bytes = value.to_bytes();
    assert_eq!(&bytes[..8], b"CPULTF01");
    assert_eq!(bytes.len(), tt::MAX_STATEMENT_BYTES);
    let decoded = Statement::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, value);
    assert_eq!(decoded.to_bytes(), bytes);
}
#[test]
fn profile_and_optimized_program_substitution_are_rejected() {
    let mut value = statement();
    value.profile[0] ^= 1;
    rejects(&value);
    let mut value = statement();
    value.optimized_hlo[31] ^= 1;
    rejects(&value);
}
#[test]
fn zero_artifact_plan_and_run_bindings_are_rejected() {
    let mut value = statement();
    value.native_artifacts = [0; 32];
    rejects(&value);
    let mut value = statement();
    value.plan = [0; 32];
    rejects(&value);
    let mut value = statement();
    value.run = [0; 32];
    rejects(&value);
}
#[test]
fn artifact_plan_and_run_bindings_are_present_in_the_wire() {
    let value = statement();
    let bytes = value.to_bytes();
    for offset in [8 + 64, 8 + 96, 8 + 128] {
        let mut changed = bytes.clone();
        changed[offset] ^= 1;
        assert_ne!(Statement::from_bytes(&changed).unwrap(), value);
    }
    // Approval of nonzero artifact/plan identities belongs to the reduction.
}
#[test]
fn every_public_architecture_dimension_is_fixed() {
    for field in 0..10 {
        let mut bytes = statement().to_bytes();
        bytes[ARCH_OFFSET + field * 8] ^= 1;
        assert_eq!(Statement::from_bytes(&bytes), Err(Error::NonCanonical));
    }
    let mut tied = statement();
    tied.architecture.tied_embeddings = true;
    rejects(&tied);
    let mut hidden = statement();
    hidden.architecture.architecture_public = false;
    rejects(&hidden);
}
#[test]
fn training_query_count_cannot_be_downgraded_to_an_inference_profile() {
    let mut value = statement();
    value.security.pcs_queries = 241;
    rejects(&value);
    let mut value = statement();
    value.security.max_native_openings = 6;
    rejects(&value);
    let mut value = statement();
    value.security.min_variables = 14;
    rejects(&value);
    // This version fixes all security declarations, including upward changes.
    let mut value = statement();
    value.security.pcs_queries = 897;
    rejects(&value);
}
#[test]
fn all_physical_roots_must_be_nonzero_hiding_and_minimum_geometry() {
    for index in 0..tt::BOUNDARY_COUNT {
        let mut value = statement();
        value.boundaries[index].root.hide = false;
        rejects(&value);
        for variables in [0, 14, 16, usize::MAX] {
            let mut value = statement();
            value.boundaries[index].root.variables = variables;
            rejects(&value);
        }
        let mut value = statement();
        value.boundaries[index].root.root = [0; 32];
        rejects(&value);
    }
}
#[test]
fn physical_root_aliases_are_rejected_even_across_different_encodings() {
    for index in 1..tt::BOUNDARY_COUNT {
        let mut value = statement();
        value.boundaries[index].root.root = value.boundaries[0].root.root;
        rejects(&value);
    }
    let mut value = statement();
    value.boundaries[34].root.root = value.boundaries[16].root.root;
    rejects(&value);
}
#[test]
fn missing_extra_duplicate_and_reordered_roles_are_rejected() {
    let mut value = statement();
    value.boundaries.pop();
    rejects(&value);
    let mut value = statement();
    value.boundaries.push(value.boundaries[0].clone());
    rejects(&value);
    for index in 0..tt::BOUNDARY_COUNT - 1 {
        let mut value = statement();
        value.boundaries.swap(index, index + 1);
        rejects(&value);
    }
    let mut value = statement();
    value.boundaries[8].role = Role::InitialFp8State(0);
    rejects(&value);
    let mut value = statement();
    value.boundaries[7].role = Role::InitialFp8State(8);
    rejects(&value);
}
#[test]
fn boundary_encoding_and_logical_word_count_are_exact() {
    for index in 0..tt::BOUNDARY_COUNT {
        let mut value = statement();
        value.boundaries[index].encoding = Encoding::Bf16Bits;
        rejects(&value);
        let mut value = statement();
        value.boundaries[index].words += 1;
        rejects(&value);
        let mut value = statement();
        value.boundaries[index].words = 0;
        rejects(&value);
    }
    for encoding in [
        Encoding::E4m3fn,
        Encoding::E5m2,
        Encoding::I32Bits,
        Encoding::U32Bits,
    ] {
        let mut value = statement();
        value.boundaries[1].encoding = encoding;
        rejects(&value);
    }
}
#[test]
fn malformed_tags_and_non_binary_booleans_are_rejected() {
    let bytes = statement().to_bytes();
    for offset in [DISCLOSURE_OFFSET, BOUNDARY_OFFSET, BOUNDARY_OFFSET + 2] {
        let mut bad = bytes.clone();
        bad[offset] = 255;
        assert_eq!(Statement::from_bytes(&bad), Err(Error::BadTag));
    }
    for offset in [ARCH_OFFSET + 80, ARCH_OFFSET + 81, BOUNDARY_OFFSET + 19] {
        let mut bad = bytes.clone();
        bad[offset] = 2;
        assert_eq!(Statement::from_bytes(&bad), Err(Error::NonCanonical));
    }
    let mut bad = bytes.clone();
    bad[BOUNDARY_OFFSET + 1] = 1;
    assert_eq!(Statement::from_bytes(&bad), Err(Error::NonCanonical));
    let mut bad = bytes.clone();
    bad[BOUNDARY_OFFSET + 7 * BOUNDARY_BYTES + 1] = 8;
    assert_eq!(Statement::from_bytes(&bad), Err(Error::BadTag));
}
#[test]
fn hostile_count_prefixes_reject_before_untrusted_allocation() {
    let bytes = statement().to_bytes();
    for count in [0, 34, 36, u64::MAX] {
        let mut bad = bytes.clone();
        bad[COUNT_OFFSET..COUNT_OFFSET + 8].copy_from_slice(&count.to_le_bytes());
        assert_eq!(Statement::from_bytes(&bad), Err(Error::BadLength));
    }
}
#[test]
fn every_truncation_trailing_bytes_and_wrong_magic_are_rejected() {
    let bytes = statement().to_bytes();
    for cut in 0..bytes.len() {
        assert!(Statement::from_bytes(&bytes[..cut]).is_err(), "cut {cut}");
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(Statement::from_bytes(&extra).is_err());
    let mut wrong = bytes.clone();
    wrong[0] ^= 1;
    assert_eq!(Statement::from_bytes(&wrong), Err(Error::BadFraming));
    assert_eq!(
        Statement::from_bytes(&vec![0; tt::MAX_STATEMENT_BYTES + 1]),
        Err(Error::BadLength)
    );
}
#[test]
fn changed_logical_lengths_cannot_hide_inside_valid_padding_geometry() {
    let mut value = statement();
    value.boundaries[7].words = 1 << tt::MIN_VARIABLES;
    rejects(&value);
    let mut value = statement();
    value.boundaries[34].words = tt::PARAMETER_WORDS - 1;
    rejects(&value);
}
