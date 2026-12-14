//! Fast structural tests only: fake root metadata never stands in for a valid
//! opening or arithmetic proof. No native proof is constructed here.
use std::collections::HashMap;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    goldilocks::Goldilocks as B,
    hash_pcs::LigeroCommitment,
    private_training::{
        argument_root_policy::CompositionInventory, compiled_layer as layer,
        compiled_optimizer as optimizer, global_word_join as join,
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
fn statement() -> optimizer::Statement {
    let layer = layer::Statement::new(
        [0x66; 32],
        std::array::from_fn(|index| root(index as u64 + 1)),
    )
    .unwrap();
    optimizer::Statement::new(
        layer,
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
fn values() -> Vec<Vec<u32>> {
    layer::ROLES
        .into_iter()
        .map(|role| {
            (0..layer::role_spec(role).words)
                .map(|coordinate| (role as usize * 10_000 + coordinate) as u32)
                .collect()
        })
        .collect()
}
fn field(words: &[u32]) -> Vec<B> {
    words.iter().map(|&word| B::from(word)).collect()
}

#[test]
fn canonical_snapshot_plan_covers_every_layer_and_page_coordinate() {
    assert_eq!(optimizer::SNAPSHOT_WORDS, 4611);
    assert_eq!(optimizer::PAGE_WORDS, 579);
    assert_eq!(optimizer::BATCH_WORDS, 9 * optimizer::BATCH_WIDTH + 3);
    let values = values();
    let packed = optimizer::pack_snapshot(&values).unwrap();
    let plan = optimizer::snapshot_plan().unwrap();
    assert_eq!(plan.table_len, packed.len());
    assert_eq!(plan.leaves.len(), 20);
    assert_eq!(join::batch_count(&plan).unwrap(), 1);
    assert!(plan.zero.is_none());
    let mut leaves = optimizer::VECTOR_ROLES
        .into_iter()
        .chain(optimizer::SCALAR_ROLES)
        .map(|role| values[role as usize].clone())
        .collect::<Vec<_>>();
    for (leaf, role) in plan.leaves[..12].iter().zip(
        optimizer::VECTOR_ROLES
            .into_iter()
            .chain(optimizer::SCALAR_ROLES),
    ) {
        assert_eq!(leaf.role, layer::role_spec(role).name);
        assert_eq!(leaf.local_len, layer::role_spec(role).words);
        assert_eq!(leaf.cells.len(), leaf.local_len);
    }
    for page in 0..optimizer::PAGE_COUNT {
        leaves.push(optimizer::pack_page(&packed, page).unwrap());
    }
    join::check_values(
        &plan,
        &field(&packed),
        &leaves.iter().map(|v| field(v)).collect::<Vec<_>>(),
    )
    .unwrap();
    let mut coverage = vec![0usize; optimizer::SNAPSHOT_WORDS];
    for leaf in &plan.leaves {
        let mut locals = leaf.cells.iter().map(|cell| cell.local).collect::<Vec<_>>();
        locals.sort_unstable();
        assert_eq!(locals, (0..leaf.local_len).collect::<Vec<_>>());
        for cell in &leaf.cells {
            coverage[cell.table] += 1;
        }
    }
    assert!(coverage[..9 * 512].iter().all(|&count| count == 2));
    assert!(coverage[9 * 512..].iter().all(|&count| count == 9));
}

#[test]
fn page_and_batch_packing_preserves_role_order_and_all512_coordinates() {
    let values = values();
    let packed = optimizer::pack_snapshot(&values).unwrap();
    let specs = optimizer::batches();
    assert_eq!(specs.len(), optimizer::BATCH_COUNT);
    let mut coverage = [0usize; 512];
    for page in 0..optimizer::PAGE_COUNT {
        let words = optimizer::pack_page(&packed, page).unwrap();
        let plan = optimizer::page_plan(page).unwrap();
        let mut leaves = Vec::new();
        for spec in specs.iter().filter(|spec| spec.page == page) {
            assert_eq!(*spec, optimizer::batch_spec(spec.index).unwrap());
            assert_eq!(spec.count, optimizer::BATCH_WIDTH);
            let batch = optimizer::pack_batch(&words, *spec).unwrap();
            assert_eq!(batch.len(), optimizer::BATCH_WORDS);
            for (block, role) in optimizer::VECTOR_ROLES.into_iter().enumerate() {
                for offset in 0..spec.count {
                    assert_eq!(
                        batch[block * spec.count + offset],
                        values[role as usize][spec.first_coordinate + offset]
                    );
                }
            }
            for (scalar, role) in optimizer::SCALAR_ROLES.into_iter().enumerate() {
                assert_eq!(batch[9 * spec.count + scalar], values[role as usize][0]);
            }
            for coordinate in spec.first_coordinate..spec.first_coordinate + spec.count {
                coverage[coordinate] += 1;
            }
            leaves.push(field(&batch));
        }
        join::check_values(&plan, &field(&words), &leaves).unwrap();
        let mut mapped = vec![0usize; optimizer::PAGE_WORDS];
        for leaf in &plan.leaves {
            assert_eq!(leaf.cells.len(), optimizer::BATCH_WORDS);
            for cell in &leaf.cells {
                mapped[cell.table] += 1;
            }
        }
        assert!(mapped[..9 * 64].iter().all(|&count| count == 1));
        assert!(
            mapped[9 * 64..]
                .iter()
                .all(|&count| count == 64 / optimizer::BATCH_WIDTH)
        );
    }
    assert!(coverage.into_iter().all(|count| count == 1));
    assert!(optimizer::batch_spec(optimizer::BATCH_COUNT).is_err());
    assert!(optimizer::pack_page(&packed, optimizer::PAGE_COUNT).is_err());
    let mut incorrect = specs[0];
    incorrect.first_coordinate += 1;
    assert!(optimizer::pack_batch(&vec![0; optimizer::PAGE_WORDS], incorrect).is_err());
}

#[test]
fn missing_duplicate_reordered_and_changed_coordinates_are_not_approved_plans() {
    let expected = optimizer::snapshot_plan().unwrap();
    let mut missing = expected.clone();
    missing.leaves[0].cells.pop();
    assert!(missing.validate().is_ok()); // Generic joins allow selected positions.
    assert_eq!(
        optimizer::validate_snapshot_plan(&missing),
        Err(optimizer::Error::Plan)
    );
    let mut duplicate = expected.clone();
    duplicate.leaves[0].cells[1].local = duplicate.leaves[0].cells[0].local;
    assert!(duplicate.validate().is_err());
    assert!(optimizer::validate_snapshot_plan(&duplicate).is_err());
    let mut wrong = expected.clone();
    wrong.leaves[0].cells[0].table += 1;
    assert!(wrong.validate().is_ok());
    assert!(optimizer::validate_snapshot_plan(&wrong).is_err());
    let mut reordered = expected;
    reordered.leaves.swap(0, 1);
    assert!(optimizer::validate_snapshot_plan(&reordered).is_err());
    let mut page = optimizer::page_plan(0).unwrap();
    page.leaves[0].cells.pop();
    assert!(optimizer::validate_page_plan(0, &page).is_err());
    assert!(optimizer::validate_page_plan(1, &optimizer::page_plan(0).unwrap()).is_err());
}

#[test]
fn root_aliases_relabelled_geometry_hiding_and_vector_shapes_fail() {
    let good = statement();
    for target in 0..3 {
        let mut bad = good.clone();
        match target {
            0 => bad.snapshot = bad.layer.boundaries[0].root.clone(),
            1 => bad.pages[0] = bad.snapshot.clone(),
            _ => bad.batches[0] = bad.pages[0].clone(),
        }
        assert_eq!(
            optimizer::validate_statement(&bad),
            Err(optimizer::Error::Root)
        );
    }
    let mut bad = good.clone();
    bad.batches[0].variables += 1;
    assert_eq!(
        optimizer::validate_statement(&bad),
        Err(optimizer::Error::Root)
    );
    let mut bad = good.clone();
    bad.snapshot.commitment.hide = false;
    assert_eq!(
        optimizer::validate_statement(&bad),
        Err(optimizer::Error::Root)
    );
    let mut bad = good.clone();
    bad.pages.pop();
    assert_eq!(
        optimizer::validate_statement(&bad),
        Err(optimizer::Error::Shape)
    );
    let mut bad = good;
    bad.batches.push(root(1000));
    assert_eq!(
        optimizer::validate_statement(&bad),
        Err(optimizer::Error::Shape)
    );
    let mut words = values();
    words[layer::Role::InitialAdamCount as usize].push(0);
    assert!(optimizer::pack_snapshot(&words).is_err());
    assert!(optimizer::pack_page(&[0; 3], 0).is_err());
}

#[test]
fn canonical_root_lists_contexts_and_every_auxiliary_root_are_bound() {
    let st = statement();
    let bridge = optimizer::snapshot_statement(&st).unwrap();
    assert_eq!(bridge.leaves.len(), 20);
    let roles = optimizer::VECTOR_ROLES
        .into_iter()
        .chain(optimizer::SCALAR_ROLES);
    for (root, role) in bridge.leaves.iter().take(12).zip(roles) {
        assert!(zkml_reduction::adamw_ssa_gkr::same_root(
            root,
            &st.layer.boundaries[role as usize].root
        ));
    }
    let norm = optimizer::norm_roots(&st).unwrap();
    assert!(zkml_reduction::adamw_ssa_gkr::same_root(
        &norm[0],
        &st.layer.boundaries[layer::Role::WeightGradientFp32 as usize].root
    ));
    assert!(zkml_reduction::adamw_ssa_gkr::same_root(
        &norm[1],
        &st.layer.boundaries[layer::Role::GradientNormFp32 as usize].root
    ));
    let original = optimizer::context(&st, b"norm").unwrap();
    for target in 0..5 {
        let mut changed = st.clone();
        match target {
            0 => changed.snapshot = root(1001),
            1 => changed.pages[optimizer::PAGE_COUNT - 1] = root(1002),
            2 => changed.batches[optimizer::BATCH_COUNT - 1] = root(1003),
            3 => {
                changed.layer.boundaries[layer::Role::OverwriteHistoriesFp32 as usize].root =
                    root(1004)
            }
            _ => changed.layer.run[0] ^= 1,
        }
        assert_ne!(original, optimizer::context(&changed, b"norm").unwrap());
        assert_ne!(
            bridge.context,
            optimizer::snapshot_statement(&changed).unwrap().context
        );
    }
    assert_ne!(
        optimizer::batch_context(&st, 0).unwrap(),
        optimizer::batch_context(&st, 1).unwrap()
    );
    assert!(optimizer::batch_context(&st, optimizer::BATCH_COUNT).is_err());
    assert!(optimizer::context(&st, b"").is_err());
    assert!(optimizer::context(&st, &[0; 129]).is_err());
    assert_ne!(
        optimizer::context(&st, b"norm").unwrap(),
        optimizer::context(&st, b"batch").unwrap()
    );
    let first = optimizer::page_statement(&st, 0).unwrap();
    assert!(zkml_reduction::adamw_ssa_gkr::same_root(
        &first.leaves[0],
        &st.batches[0]
    ));
    assert_eq!(
        first.leaves.len(),
        optimizer::PAGE_WIDTH / optimizer::BATCH_WIDTH
    );
}

#[test]
fn backward_substitution_control_changes_an_actual_consumed_root() {
    // Structural regression only: cryptographic rejection is exercised by the
    // stream's genuine-proof control. Swapping an unrelated master root would
    // change the context but leave the direct backward join targets unchanged.
    let st = statement();
    let before = optimizer::expected_packets(&st).unwrap();
    let gradient = layer::Role::WeightGradientFp32 as usize;
    let next_master = layer::Role::NextMasterFp32 as usize;
    let source = &st.layer.boundaries[gradient].root;
    assert!(
        before[5]
            .iter()
            .any(|root| zkml_reduction::adamw_ssa_gkr::same_root(root, source))
    );
    let mut changed = st.clone();
    let old = changed.layer.boundaries[gradient].root.clone();
    changed.layer.boundaries[gradient].root = changed.layer.boundaries[next_master].root.clone();
    changed.layer.boundaries[next_master].root = old;
    optimizer::validate_statement(&changed).unwrap();
    let after = optimizer::expected_packets(&changed).unwrap();
    assert_eq!(before[5].len(), after[5].len());
    assert_eq!(
        before[5]
            .iter()
            .zip(&after[5])
            .filter(|(a, b)| !zkml_reduction::adamw_ssa_gkr::same_root(a, b))
            .count(),
        1
    );
    assert_ne!(
        zkml_reduction::private_training::compiled_backward::context(&st.layer).unwrap(),
        zkml_reduction::private_training::compiled_backward::context(&changed.layer).unwrap()
    );
}

#[test]
fn whole_lifetime_opening_inventory_reserves_metadata_without_claiming_its_proof() {
    let st = statement();
    let packets = optimizer::expected_packets(&st).unwrap();
    assert_eq!(packets.len(), 7 + optimizer::BATCH_COUNT);
    assert_eq!(packets[6].len(), 2);
    assert!(packets[7..].iter().all(|roots| roots.len() == 1));
    let inventory = optimizer::inventory(&st).unwrap();
    assert_eq!(inventory.recorded(), 0);
    assert_eq!(inventory.expected_packets(), packets.len());
    assert!(inventory.finish().is_err()); // No fake arithmetic proof is supplied.
    let charges = optimizer::opening_charges(&st).unwrap();
    assert_eq!(
        charges.len(),
        layer::ROLE_COUNT + 1 + optimizer::PAGE_COUNT + optimizer::BATCH_COUNT
    );
    let counts: HashMap<_, _> = charges
        .into_iter()
        .map(|(root, count)| (root.commitment.root, count))
        .collect();
    for (role, expected) in [
        (layer::Role::ComputeScalesBf16, 5),
        (layer::Role::MasterFp32, 3),
        (layer::Role::WeightGradientFp32, 3),
        (layer::Role::GradientNormFp32, 2),
        (layer::Role::OverwriteHistoriesFp32, 1),
    ] {
        assert_eq!(
            counts[&st.layer.boundaries[role as usize].root.commitment.root],
            expected
        );
    }
    assert_eq!(counts[&st.snapshot.commitment.root], 1);
    for root in &st.pages {
        assert_eq!(
            counts[&root.commitment.root],
            1 + (64 / optimizer::BATCH_WIDTH).div_ceil(join::BATCH_SIZE)
        );
    }
    for root in &st.batches {
        assert_eq!(counts[&root.commitment.root], 2);
    }
    assert!(
        counts
            .values()
            .all(|&count| count <= pcs::MAX_NATIVE_OPENINGS)
    );
    let mut extra = optimizer::extra_opening_charges(&st).unwrap();
    extra.push((
        st.layer.boundaries[layer::Role::ComputeScalesBf16 as usize]
            .root
            .clone(),
        1,
    ));
    assert!(CompositionInventory::new(&packets, &extra).is_err());
}

#[test]
fn statement_codec_is_bounded_canonical_and_rejects_truncations() {
    let st = statement();
    let bytes = optimizer::statement_to_bytes(&st);
    assert!(bytes.len() <= optimizer::MAX_STATEMENT_BYTES);
    let decoded = optimizer::statement_from_bytes(&bytes).unwrap();
    assert_eq!(optimizer::statement_to_bytes(&decoded), bytes);
    for length in [0, 7, 16, 24, bytes.len() - 1] {
        assert!(optimizer::statement_from_bytes(&bytes[..length]).is_err());
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(optimizer::statement_from_bytes(&trailing).is_err());
    let mut wrong_width = bytes.clone();
    wrong_width[8..16].copy_from_slice(&3u64.to_le_bytes());
    assert!(optimizer::statement_from_bytes(&wrong_width).is_err());
    let mut malicious_length = bytes.clone();
    malicious_length[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(optimizer::statement_from_bytes(&malicious_length).is_err());
    let page_len = 24 + layer::statement_to_bytes(&st.layer).len() + 41;
    let mut malicious_pages = bytes.clone();
    malicious_pages[page_len..page_len + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(optimizer::statement_from_bytes(&malicious_pages).is_err());
    let batch_len = page_len + 8 + 41 * optimizer::PAGE_COUNT;
    let mut malicious_batches = bytes;
    malicious_batches[batch_len..batch_len + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(optimizer::statement_from_bytes(&malicious_batches).is_err());
}

#[test]
fn numerical_layer_profile_and_all8_relation_descriptors_stay_frozen() {
    let hex = |bytes: &[u8]| {
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    assert_eq!(
        hex(&layer::CPU_PROFILE),
        "141477e1fcfb68a428338a1eaa33fdee66e2428ff1eea70c0e097fb64be50e22"
    );
    assert_eq!(
        hex(&layer::relation_plan_digest()),
        "1ad321d62881d308c19486c8579f9cdcb2c0c0df987bb19611052df23e541705"
    );
    assert_eq!(optimizer::VECTOR_ROLES.len(), 9);
    assert_eq!(optimizer::SCALAR_ROLES.len(), 3);
}
