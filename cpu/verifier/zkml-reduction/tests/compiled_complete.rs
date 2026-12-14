//! Fast policy/registry tests. Fake root metadata are NOT arithmetic proofs.
//! Genuine packet substitutions are exercised by the separate streaming binary.
use std::collections::HashMap;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    adamw_ssa_gkr::same_root,
    hash_pcs::LigeroCommitment,
    private_training::{
        compiled_complete as complete, compiled_layer as layer, compiled_metadata as metadata,
        compiled_optimizer as optimizer, compiled_prefix as prefix,
    },
};
fn root(index: u64) -> Root {
    let mut digest = [0u8; 32];
    digest[..8].copy_from_slice(&index.to_le_bytes());
    Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding(digest, true),
    }
}
fn statement() -> complete::Statement {
    optimizer::Statement::new(
        layer::Statement::new([0x83; 32], std::array::from_fn(|i| root(i as u64 + 1))).unwrap(),
        root(100),
        (0..optimizer::PAGE_COUNT)
            .map(|i| root(200 + i as u64))
            .collect(),
        (0..optimizer::BATCH_COUNT)
            .map(|i| root(300 + i as u64))
            .collect(),
    )
    .unwrap()
}
#[test]
fn full_schedule_preserves_all48_old_positions_then_requires_terminal_metadata() {
    assert_eq!(complete::OPTIMIZER_ARITHMETIC_PACKETS, 39);
    assert_eq!(complete::ARITHMETIC_PACKETS, 40);
    assert_eq!(complete::JOIN_PACKETS, 9);
    assert_eq!(complete::METADATA_PACKET, 48);
    assert_eq!(complete::METADATA_INDEX, 48);
    assert_eq!(complete::TOTAL_PACKETS, 49);
    for (i, stage) in prefix::STAGES.into_iter().enumerate() {
        assert_eq!(
            complete::packet_kind(i),
            Ok(complete::PacketKind::Prefix(stage))
        );
    }
    assert_eq!(complete::packet_kind(6), Ok(complete::PacketKind::Norm));
    let mut coverage = [0usize; 512];
    for batch in 0..optimizer::BATCH_COUNT {
        assert_eq!(
            complete::packet_kind(7 + batch),
            Ok(complete::PacketKind::OptimizerBatch(batch))
        );
        let spec = optimizer::batch_spec(batch).unwrap();
        for coordinate in spec.first_coordinate..spec.first_coordinate + spec.count {
            coverage[coordinate] += 1;
        }
    }
    assert!(coverage.into_iter().all(|n| n == 1));
    assert_eq!(
        complete::packet_kind(39),
        Ok(complete::PacketKind::SnapshotJoin)
    );
    for page in 0..8 {
        assert_eq!(
            complete::packet_kind(40 + page),
            Ok(complete::PacketKind::PageJoin(page))
        );
    }
    assert_eq!(
        complete::packet_kind(48),
        Ok(complete::PacketKind::Metadata)
    );
    assert_eq!(complete::packet_kind(49), Err(complete::Error::Index));
    assert_eq!(
        (0..49)
            .filter(|&i| complete::packet_kind(i).unwrap().is_argument())
            .count(),
        40
    );
}
#[test]
fn metadata_is_actual_fortieth_argument_not_double_charged_reservation() {
    let st = statement();
    let expected = complete::expected_arguments(&st).unwrap();
    let old = optimizer::expected_packets(&st).unwrap();
    assert_eq!(expected.len(), 40);
    assert_eq!(old.len(), 39);
    for (new, old) in expected.iter().zip(old) {
        assert_eq!(new.len(), old.len());
        assert!(new.iter().zip(old).all(|(a, b)| same_root(a, &b)));
    }
    let terminal = metadata::expected_roots(&st.layer).unwrap();
    assert_eq!(expected[39].len(), 6);
    assert!(
        expected[39]
            .iter()
            .zip(terminal)
            .all(|(a, b)| same_root(a, &b))
    );
    let mut full = HashMap::new();
    for root in expected.into_iter().flatten() {
        *full.entry(root.commitment.root).or_insert(0usize) += 1;
    }
    for (root, n) in optimizer::join_opening_charges(&st).unwrap() {
        *full.entry(root.commitment.root).or_insert(0) += n;
    }
    let old = optimizer::opening_charges(&st)
        .unwrap()
        .into_iter()
        .map(|(r, n)| (r.commitment.root, n))
        .collect::<HashMap<_, _>>();
    assert_eq!(full, old);
    assert_eq!(full.len(), 67);
    assert_eq!(
        full[&st.layer.boundaries[layer::Role::ComputeScalesBf16 as usize]
            .root
            .commitment
            .root],
        5
    );
    assert!(full.values().all(|&n| n <= pcs::MAX_NATIVE_OPENINGS));
    let census = complete::inventory(&st).unwrap();
    assert_eq!(census.recorded(), 0);
    assert_eq!(census.expected_packets(), 40);
    assert!(census.finish().is_err());
}
#[test]
fn statement_or_missing_terminal_packet_cannot_claim_complete_layer() {
    let st = statement();
    assert_eq!(
        layer::verify_full_layer(&st.layer),
        Err(layer::Error::ProofBundleRequired)
    );
    assert_eq!(
        complete::Verifier::new(st).unwrap().finish(),
        Err(complete::Error::Incomplete)
    );
}
#[test]
fn out_of_order_terminal_metadata_and_wrong_packet_type_poison_the_verifier() {
    let mut v = complete::Verifier::new(statement()).unwrap();
    assert_eq!(
        v.accept_argument_bytes(48, &[]),
        Err(complete::Error::Order)
    );
    assert_eq!(
        v.accept_argument_bytes(0, &[]),
        Err(complete::Error::Poisoned)
    );
    assert_eq!(v.recorded_arguments(), 0);
    assert_eq!(v.finish(), Err(complete::Error::Poisoned));
    let mut v = complete::Verifier::new(statement()).unwrap();
    assert_eq!(v.accept_join_bytes(0, &[]), Err(complete::Error::Kind));
    assert_eq!(v.finish(), Err(complete::Error::Poisoned));
}
#[test]
fn malformed_proof_bytes_do_not_advance_or_reset_the_census() {
    let mut v = complete::Verifier::new(statement()).unwrap();
    assert_eq!(v.accept_argument_bytes(0, &[]), Err(complete::Error::Proof));
    assert_eq!(v.next_packet(), 0);
    assert_eq!(v.recorded_arguments(), 0);
    assert_eq!(
        v.accept_argument_bytes(0, &[]),
        Err(complete::Error::Poisoned)
    );
    assert_eq!(v.finish(), Err(complete::Error::Poisoned));
}
#[test]
fn approved_registry_owns_program_groups_roots_and_existing_contexts() {
    let st = statement();
    for (index, stage) in prefix::STAGES
        .into_iter()
        .enumerate()
        .chain([(48, layer::Stage::QuantizationStateOverwrite)])
    {
        let a = complete::approved_argument(&st, index).unwrap();
        assert_eq!(
            Some(a.program.digest()),
            layer::arithmetic_program_digest(stage).unwrap()
        );
        assert_eq!(a.roots.len(), a.groups.len());
    }
    let a = complete::approved_argument(&st, 48).unwrap();
    let (program, groups) = metadata::approved().unwrap();
    assert_eq!(a.program, program);
    assert_eq!(a.groups, groups);
    assert_eq!(a.context, metadata::context(&st.layer).unwrap());
    assert!(
        a.roots
            .iter()
            .zip(metadata::expected_roots(&st.layer).unwrap())
            .all(|(a, b)| same_root(a, &b))
    );
    let norm = complete::approved_argument(&st, 6).unwrap();
    assert_eq!(norm.context, optimizer::norm_context(&st).unwrap());
    let batch = complete::approved_argument(&st, 7).unwrap();
    assert_eq!(batch.context, optimizer::batch_context(&st, 0).unwrap());
    assert!(matches!(
        complete::approved_argument(&st, 39),
        Err(complete::Error::Kind)
    ));
    assert!(complete::join_plan(48).is_err());
}
#[test]
fn wrong_metadata_root_and_context_are_distinct_from_the_approved_relation() {
    let st = statement();
    let before = complete::approved_argument(&st, 48).unwrap();
    let mut changed = st.clone();
    let target = layer::Role::OverwriteHistoriesFp32 as usize;
    let old = changed.layer.boundaries[target].root.clone();
    changed.layer.boundaries[target].root = changed.layer.boundaries
        [layer::Role::MasterFp32 as usize]
        .root
        .clone();
    changed.layer.boundaries[layer::Role::MasterFp32 as usize].root = old;
    let after = complete::approved_argument(&changed, 48).unwrap();
    assert_eq!(before.program, after.program);
    assert_eq!(before.groups, after.groups);
    assert_ne!(before.context, after.context);
    assert_eq!(
        before
            .roots
            .iter()
            .zip(&after.roots)
            .filter(|(a, b)| !same_root(a, b))
            .count(),
        1
    );
    let mut wrong_program = before.program.clone();
    wrong_program.linear[0].constant += zkml_reduction::goldilocks::Goldilocks::from(1u64);
    assert_ne!(before.program.digest(), wrong_program.digest());
    let mut changed = st;
    changed.layer.run[0] ^= 1;
    assert_ne!(
        before.context,
        complete::approved_argument(&changed, 48).unwrap().context
    );
}
#[test]
fn invalid_profiles_root_aliases_or_hiding_are_rejected_before_packet_processing() {
    for variant in 0..3 {
        let mut st = statement();
        match variant {
            0 => st.layer.profile[0] ^= 1,
            1 => st.batches[0] = st.snapshot.clone(),
            _ => {
                st.layer.boundaries[layer::Role::ComputeScalesBf16 as usize]
                    .root
                    .commitment
                    .hide = false
            }
        }
        assert!(complete::Verifier::new(st).is_err());
    }
}
#[test]
fn complete_policy_keeps_old_statement_codec_and_all_eight_numerical_descriptors() {
    let st = statement();
    let bytes = optimizer::statement_to_bytes(&st);
    let decoded = optimizer::statement_from_bytes(&bytes).unwrap();
    assert_eq!(optimizer::statement_to_bytes(&decoded), bytes);
    assert!(complete::Verifier::new(decoded).is_ok());
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    assert_eq!(
        hex(&layer::CPU_PROFILE),
        "141477e1fcfb68a428338a1eaa33fdee66e2428ff1eea70c0e097fb64be50e22"
    );
    assert_eq!(
        hex(&layer::relation_plan_digest()),
        "1ad321d62881d308c19486c8579f9cdcb2c0c0df987bb19611052df23e541705"
    );
}
