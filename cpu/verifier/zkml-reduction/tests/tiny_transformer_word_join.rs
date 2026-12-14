//! Public-schedule algebra/codec checks; synthetic roots are not proof fixtures.
use ark_ff::{One, PrimeField, Zero};
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Query, Response, Root},
    goldilocks::{Goldilocks as B, Goldilocks2 as E, lift},
    hash_pcs::LigeroCommitment,
    private_training::tiny_transformer_word_join::{
        self as join, Pair, Plan, Proof, RootSlot, Statement,
    },
};
fn root(tag: u8) -> Root {
    Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([tag; 32], true),
    }
}
fn plan() -> Plan {
    Plan {
        slots: vec![
            RootSlot {
                role: "source".into(),
                words: 3,
            },
            RootSlot {
                role: "reordered-copy".into(),
                words: 3,
            },
        ],
        pairs: vec![
            Pair {
                left_slot: 0,
                left_index: 0,
                right_slot: 1,
                right_index: 1,
            },
            Pair {
                left_slot: 0,
                left_index: 1,
                right_slot: 1,
                right_index: 2,
            },
            Pair {
                left_slot: 0,
                left_index: 2,
                right_slot: 1,
                right_index: 0,
            },
        ],
    }
}
fn statement(plan: &Plan) -> Statement {
    Statement::new(
        plan,
        (1..=plan.slots.len()).map(|tag| root(tag as u8)).collect(),
        b"independently-approved-test-context".to_vec(),
    )
    .unwrap()
}
fn evaluate(plan: &Plan, st: &Statement, words: &[Vec<B>]) -> E {
    let (forms, _) = join::parameters(plan, st).unwrap();
    forms
        .iter()
        .zip(words)
        .map(|(form, words)| {
            assert_eq!(form.row, vec![E::one(), E::zero()]);
            words
                .iter()
                .zip(&form.column)
                .map(|(&word, &coefficient)| lift(word) * coefficient)
                .sum::<E>()
        })
        .sum()
}

#[test]
fn arbitrary_indexed_equalities_bind_values_without_public_per_root_claims() {
    let plan = plan();
    let st = statement(&plan);
    let words = vec![
        vec![B::from(5u32), B::from(8u32), B::from(13u32)],
        vec![B::from(13u32), B::from(5u32), B::from(8u32)],
    ];
    join::check_values(&plan, &words.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
    assert!(evaluate(&plan, &st, &words).is_zero());
    for slot in 0..2 {
        for index in 0..3 {
            let mut altered = words.clone();
            altered[slot][index] += B::one();
            assert!(
                join::check_values(
                    &plan,
                    &altered.iter().map(Vec::as_slice).collect::<Vec<_>>()
                )
                .is_err()
            );
            // A coherent wrong committed word changes the actual native linear
            // claim; no host "equality certificate" can force this claim to zero.
            assert!(!evaluate(&plan, &st, &altered).is_zero());
        }
    }
    assert!(
        join::opening_charges(&plan, &st)
            .unwrap()
            .iter()
            .all(|(_, count)| *count == 1)
    );
}

#[test]
fn full_context_all_roots_role_names_and_ordered_pairs_bind_before_coefficients() {
    let plan = plan();
    let st = statement(&plan);
    let original = join::parameters(&plan, &st).unwrap().0;
    let changed = |candidate: &Statement| {
        let forms = join::parameters(&plan, candidate).unwrap().0;
        assert!(
            forms
                .iter()
                .zip(&original)
                .any(|(a, b)| a.column != b.column)
        );
    };
    let mut context = st.clone();
    context.context.push(1);
    changed(&context);
    for index in 0..2 {
        let mut roots = st.clone();
        roots.roots[index] = root(0xa0 + index as u8);
        changed(&roots);
    }
    let mut reversed = plan.clone();
    reversed.pairs.swap(0, 2);
    assert_ne!(
        join::plan_digest(&plan).unwrap(),
        join::plan_digest(&reversed).unwrap()
    );
    let reversed_st = Statement::new(&reversed, st.roots.clone(), st.context.clone()).unwrap();
    let reversed_forms = join::parameters(&reversed, &reversed_st).unwrap().0;
    assert!(
        reversed_forms
            .iter()
            .zip(&original)
            .any(|(a, b)| a.column != b.column)
    );
    let mut renamed = plan.clone();
    renamed.slots[1].role = "another-approved-role".into();
    assert_ne!(
        join::plan_digest(&renamed).unwrap(),
        join::plan_digest(&plan).unwrap()
    );
    let mut stale = st.clone();
    stale.plan_sha256[0] ^= 1;
    assert!(join::parameters(&plan, &stale).is_err());
}

#[test]
fn malformed_slots_roots_contexts_and_every_index_fail_closed() {
    let original = plan();
    for words in [0, join::MAX_WORDS + 1] {
        let mut bad = original.clone();
        bad.slots[0].words = words;
        assert!(bad.validate().is_err());
    }
    for name in ["", "not a role", "ünicode"] {
        let mut bad = original.clone();
        bad.slots[0].role = name.into();
        assert!(bad.validate().is_err());
    }
    let mut bad = original.clone();
    bad.slots[1].role = bad.slots[0].role.clone();
    assert!(bad.validate().is_err());
    for field in 0..4 {
        let mut bad = original.clone();
        let pair = &mut bad.pairs[0];
        match field {
            0 => pair.left_slot = usize::MAX,
            1 => pair.left_index = 3,
            2 => pair.right_slot = 2,
            _ => pair.right_index = usize::MAX,
        }
        assert!(bad.validate().is_err());
    }
    let mut bad = original.clone();
    bad.pairs[0].right_slot = 0;
    bad.pairs[0].right_index = 0;
    assert!(bad.validate().is_err());
    let mut bad = original.clone();
    bad.slots.push(RootSlot {
        role: "unused".into(),
        words: 1,
    });
    assert!(bad.validate().is_err());
    let mut bad = original.clone();
    bad.pairs.clear();
    assert!(bad.validate().is_err());
    let st = statement(&original);
    for change in 0..6 {
        let mut bad = st.clone();
        match change {
            0 => bad.roots[0].variables += 1,
            1 => bad.roots[0].commitment.hide = false,
            2 => bad.roots[0].commitment.root = [0; 32],
            3 => bad.roots[1] = bad.roots[0].clone(),
            4 => bad.context.clear(),
            _ => bad.context = vec![0; join::MAX_CONTEXT + 1],
        }
        assert!(bad.validate(&original).is_err());
    }
}

#[test]
fn parent_and_31_full_first_row_copies_cost_one_opening_per_physical_root() {
    let slots = (0..32)
        .map(|index| RootSlot {
            role: format!("approved-page-{index:02}"),
            words: join::MAX_WORDS,
        })
        .collect();
    let pairs = (1..32)
        .flat_map(|child| {
            (0..join::MAX_WORDS).map(move |index| Pair {
                left_slot: 0,
                left_index: index,
                right_slot: child,
                right_index: index,
            })
        })
        .collect();
    let plan = Plan { slots, pairs };
    plan.validate().unwrap();
    assert_eq!(plan.pairs.len(), 507904);
    let st = statement(&plan);
    let charges = join::opening_charges(&plan, &st).unwrap();
    assert_eq!(charges.len(), 32);
    assert!(charges.iter().all(|(_, n)| *n == 1));
    assert_eq!(join::native_proof_bytes(&plan, &st).unwrap(), 67_013_392);
    assert!(
        join::native_proof_bytes(&plan, &st).unwrap()
            < zkml_reduction::adamw_pcs_wire::MAX_PACKET_BYTES
    );
    let words = vec![vec![B::zero(); join::MAX_WORDS]; 32];
    assert!(evaluate(&plan, &st, &words).is_zero());
    let mut bad = words.clone();
    bad[31][join::MAX_WORDS - 1] = B::one();
    assert!(!evaluate(&plan, &st, &bad).is_zero());
    assert_eq!(
        join::plan_from_bytes(&join::plan_to_bytes(&plan)).unwrap(),
        plan
    );
}

#[test]
fn plan_and_statement_codecs_are_canonical_and_reject_hostile_lengths() {
    let plan = plan();
    let st = statement(&plan);
    let bytes = join::plan_to_bytes(&plan);
    assert_eq!(join::plan_from_bytes(&bytes).unwrap(), plan);
    let st_bytes = join::statement_to_bytes(&st);
    let decoded = join::statement_from_bytes(&plan, &st_bytes).unwrap();
    assert_eq!(join::statement_to_bytes(&decoded), st_bytes);
    for n in [0, 7, bytes.len() - 1] {
        assert!(join::plan_from_bytes(&bytes[..n]).is_err());
    }
    for n in [0, 7, st_bytes.len() - 1] {
        assert!(join::statement_from_bytes(&plan, &st_bytes[..n]).is_err());
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(join::plan_from_bytes(&trailing).is_err());
    let mut trailing = st_bytes.clone();
    trailing.push(0);
    assert!(join::statement_from_bytes(&plan, &trailing).is_err());
    let mut hostile = bytes.clone();
    hostile[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(join::plan_from_bytes(&hostile).is_err());
    let mut hostile = st_bytes.clone();
    hostile[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(join::statement_from_bytes(&plan, &hostile).is_err());
    let mut hostile = bytes.clone();
    hostile[24] = 0xff;
    assert!(join::plan_from_bytes(&hostile).is_err());
}

fn synthetic_shape(st: &Statement) -> Proof {
    // Codec-shape fixture ONLY. Zero paths/masks are deliberately not proofs.
    let responses = st
        .roots
        .iter()
        .map(|root| {
            let (rows, columns, encoded, pad) = pcs::geometry(root).unwrap();
            let depth = encoded.trailing_zeros() as usize;
            let q = Query {
                index: 0,
                original: vec![B::zero(); rows],
                original_path: vec![[0; 32]; depth],
                mask: E::zero(),
                mask_nonce: [0; pcs::MASK_NONCE_BYTES],
                mask_path: vec![[0; 32]; depth],
                code_blind: E::zero(),
                code_blind_nonce: [0; pcs::MASK_NONCE_BYTES],
                code_blind_path: vec![[0; 32]; depth],
            };
            Response {
                mask_root: [0; 32],
                code_blind_root: [0; 32],
                blended: vec![E::zero(); columns + pad],
                code_test: vec![E::zero(); columns + pad],
                queries: vec![q; pcs::QUERIES],
            }
        })
        .collect();
    Proof {
        opening: pcs::Proof { responses },
    }
}
#[test]
fn native_proof_codec_checks_exact_geometry_and_canonical_fields_without_accepting_fakes() {
    let plan = plan();
    let st = statement(&plan);
    let proof = synthetic_shape(&st);
    let bytes = join::proof_to_bytes(&proof);
    assert_eq!(
        bytes.len(),
        join::native_proof_bytes(&plan, &st).unwrap() + 16
    );
    let decoded = join::proof_from_bytes(&plan, &st, &bytes).unwrap();
    assert_eq!(join::proof_to_bytes(&decoded), bytes);
    assert!(join::verify(&plan, &st, &decoded).is_err());
    let mut field = bytes.clone();
    field[104..112].copy_from_slice(&B::MODULUS.0[0].to_le_bytes());
    assert!(join::proof_from_bytes(&plan, &st, &field).is_err());
    let mut length = bytes.clone();
    length[96..104].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(join::proof_from_bytes(&plan, &st, &length).is_err());
    let mut magic = bytes.clone();
    magic[0] ^= 1;
    assert!(join::proof_from_bytes(&plan, &st, &magic).is_err());
    assert!(join::proof_from_bytes(&plan, &st, &bytes[..bytes.len() - 1]).is_err());
    let mut trailing = bytes;
    trailing.push(0);
    assert!(join::proof_from_bytes(&plan, &st, &trailing).is_err());
}
