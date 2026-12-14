use super::*;
use crate::goldilocks::Goldilocks as B;
use ark_ff::{One, Zero};
const LABEL: &[u8] = b"native-positional-multiproof-tests-v1";
const CONTEXT: &[u8] = b"same-ordered-zero-codeword";
fn constant_tree(mut leaf: Hash, depth: usize) -> (Hash, Vec<Hash>) {
    let mut p = Vec::new();
    for _ in 0..depth {
        p.push(leaf);
        leaf = crate::hash_pcs::hash_pair(&leaf, &leaf)
    }
    (leaf, p)
}
/// Adversarial deterministic zero codewords are valid algebraic fixtures, not
/// samples of honest hiding randomness. The separate integration pilot uses
/// FreshCommitment and OS entropy for its genuine generated openings.
fn fixture(claim: E) -> (Vec<Root>, Vec<Functional>, super::super::Proof) {
    let placeholder = Root {
        variables: MIN_VARIABLES,
        commitment: crate::hash_pcs::LigeroCommitment::with_hiding([1; 32], true),
    };
    let (rows, columns, encoded, pad) = geometry(&placeholder).unwrap();
    let depth = encoded.trailing_zeros() as usize;
    let original = vec![B::zero(); rows];
    let (ro, op) = constant_tree(hash_col(&original), depth);
    let mn = [1; MASK_NONCE_BYTES];
    let bn = [2; MASK_NONCE_BYTES];
    let (rm, mp) = constant_tree(hash_private_mask_leaf(&E::zero(), &mn), depth);
    let (rb, bp) = constant_tree(hash_private_mask_leaf(&E::zero(), &bn), depth);
    let roots = vec![Root {
        variables: MIN_VARIABLES,
        commitment: crate::hash_pcs::LigeroCommitment::with_hiding(ro, true),
    }];
    let mut form = Functional {
        row: vec![E::zero(); rows],
        column: vec![E::zero(); columns],
    };
    form.row[0] = E::one();
    form.column[0] = E::one();
    let forms = vec![form];
    let mut r = Response {
        mask_root: rm,
        blended: vec![E::zero(); columns + pad],
        code_blind_root: rb,
        code_test: vec![E::zero(); columns + pad],
        queries: Vec::new(),
    };
    let mut t = Transcript::new(LABEL);
    bind_statement(&roots, &forms, claim, CONTEXT, &mut t).unwrap();
    bind_masks(&[rm], &[rb], &roots, &mut t).unwrap();
    bind_responses(std::slice::from_ref(&r), &mut t);
    for _ in 0..QUERIES {
        let index = challenge_index::<B>(&mut t, encoded);
        r.queries.push(Query {
            index,
            original: original.clone(),
            original_path: op.clone(),
            mask: E::zero(),
            mask_nonce: mn,
            mask_path: mp.clone(),
            code_blind: E::zero(),
            code_blind_nonce: bn,
            code_blind_path: bp.clone(),
        })
    }
    (roots, forms, super::super::Proof { responses: vec![r] })
}
#[test]
fn native_multiproof_replays_same_statement_and_next_transcript_challenge() {
    let (roots, forms, p) = fixture(E::zero());
    let m = from_legacy(&roots, &p).unwrap();
    let bytes = to_bytes(&roots, &m).unwrap();
    assert_eq!(bytes.len(), encoded_len(&roots, &m).unwrap());
    let decoded = from_bytes(&roots, &bytes).unwrap();
    assert_eq!(to_bytes(&roots, &decoded).unwrap(), bytes);
    let mut old_t = Transcript::new(LABEL);
    super::super::verify(&roots, &forms, E::zero(), CONTEXT, &p, &mut old_t).unwrap();
    let mut new_t = Transcript::new(LABEL);
    let stats =
        verify_with_stats(&roots, &forms, E::zero(), CONTEXT, &decoded, &mut new_t).unwrap();
    assert_eq!(
        challenge_goldilocks2(&mut old_t),
        challenge_goldilocks2(&mut new_t)
    );
    assert_eq!(stats.query_occurrences, QUERIES);
    assert!(stats.parent_hashes < QUERIES * 3 * 15);
    assert_eq!(
        stats.frontier_hashes,
        m.frontiers
            .iter()
            .map(|x| x.original.len() + x.mask.len() + x.code_blind.len())
            .sum::<usize>()
    );
    assert!(
        decoded
            .data
            .responses
            .iter()
            .flat_map(|r| &r.queries)
            .all(|q| q.original_path.is_empty()
                && q.mask_path.is_empty()
                && q.code_blind_path.is_empty())
    );
    assert!(
        super::super::verify(
            &roots,
            &forms,
            E::zero(),
            CONTEXT,
            &decoded.data,
            &mut Transcript::new(LABEL)
        )
        .is_err()
    );
}
#[test]
fn native_multiproof_common_claim_guard_is_load_bearing_even_for_consistent_queries() {
    let (roots, forms, p) = fixture(E::one());
    let m = from_legacy(&roots, &p).unwrap();
    assert_eq!(
        verify(
            &roots,
            &forms,
            E::one(),
            CONTEXT,
            &m,
            &mut Transcript::new(LABEL)
        ),
        Err(Error::Claim)
    );
}
#[test]
fn native_multiproof_canonical_mutations_parse_before_cryptographic_rejection() {
    let (roots, forms, p) = fixture(E::zero());
    let m = from_legacy(&roots, &p).unwrap();
    for mode in 0..9 {
        let mut bad = m.clone();
        let r = &mut bad.data.responses[0];
        match mode {
            0 => bad.frontiers[0].original[0][0] ^= 1,
            1 => bad.frontiers[0].mask[0][0] ^= 1,
            2 => bad.frontiers[0].code_blind[0][0] ^= 1,
            3 => r.queries[0].original[0] += B::one(),
            4 => r.queries[0].mask += E::one(),
            5 => r.queries[0].mask_nonce[0] ^= 1,
            6 => r.queries[0].code_blind += E::one(),
            7 => r.queries[0].code_blind_nonce[0] ^= 1,
            _ => r.mask_root[0] ^= 1,
        }
        let encoded = to_bytes(&roots, &bad).unwrap();
        let bad = from_bytes(&roots, &encoded).unwrap();
        assert!(
            verify(
                &roots,
                &forms,
                E::zero(),
                CONTEXT,
                &bad,
                &mut Transcript::new(LABEL)
            )
            .is_err(),
            "mode={mode}"
        );
    }
    assert!(
        verify(
            &roots,
            &forms,
            E::zero(),
            b"wrong context",
            &m,
            &mut Transcript::new(LABEL)
        )
        .is_err()
    );
    let mut wrong = roots.clone();
    wrong[0].commitment.root[0] ^= 1;
    assert!(
        verify(
            &wrong,
            &forms,
            E::zero(),
            CONTEXT,
            &m,
            &mut Transcript::new(LABEL)
        )
        .is_err()
    );
}
#[test]
fn native_multiproof_rejects_missing_extra_frontier_paths_and_wrong_profiles() {
    let (roots, forms, p) = fixture(E::zero());
    let m = from_legacy(&roots, &p).unwrap();
    let bytes = to_bytes(&roots, &m).unwrap();
    for mode in 0..3 {
        let mut bad = m.clone();
        match mode {
            0 => {
                bad.frontiers[0].original.pop();
            }
            1 => {
                bad.frontiers[0].mask.pop();
            }
            _ => {
                bad.frontiers[0].code_blind.pop();
            }
        }
        assert!(to_bytes(&roots, &bad).is_err());
        assert!(
            verify(
                &roots,
                &forms,
                E::zero(),
                CONTEXT,
                &bad,
                &mut Transcript::new(LABEL)
            )
            .is_err()
        );
    }
    let mut bad = m.clone();
    bad.frontiers[0].mask.push([0; 32]);
    assert!(to_bytes(&roots, &bad).is_err());
    let mut bad = m.clone();
    bad.data.responses[0].queries[0].original_path.push([0; 32]);
    assert!(to_bytes(&roots, &bad).is_err());
    assert!(
        verify(
            &roots,
            &forms,
            E::zero(),
            CONTEXT,
            &bad,
            &mut Transcript::new(LABEL)
        )
        .is_err()
    );
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(from_bytes(&roots, &extra).is_err());
    assert!(from_bytes(&roots, &bytes[..bytes.len() - 1]).is_err());
    let mut wrong = bytes.clone();
    wrong[0] ^= 1;
    assert!(from_bytes(&roots, &wrong).is_err());
    let legacy = crate::adamw_pcs_wire::joint_to_bytes(&p);
    let compact = crate::adamw_pcs_wire::joint_to_compact_bytes(&p);
    assert!(from_bytes(&roots, &legacy).is_err());
    assert!(from_bytes(&roots, &compact).is_err());
    assert!(crate::adamw_pcs_wire::joint_from_bytes(&bytes, 1).is_err());
    assert!(crate::adamw_pcs_wire::joint_from_compact_bytes(&bytes, 1).is_err());
}
fn tree(mut leaves: Vec<Hash>) -> Vec<Vec<Hash>> {
    let mut levels = vec![leaves.clone()];
    while leaves.len() > 1 {
        leaves = leaves
            .chunks_exact(2)
            .map(|x| crate::hash_pcs::hash_pair(&x[0], &x[1]))
            .collect();
        levels.push(leaves.clone())
    }
    levels
}
#[test]
fn positional_frontier_has_unique_order_and_duplicate_occurrences_are_not_deduplicated() {
    let levels = tree(
        (0..64)
            .map(|i| hash_col(&[B::from(i as u64), B::from((i * 3) as u64)]))
            .collect(),
    );
    let indices = [0usize, 1, 3, 7, 7, 8, 63];
    let mut queries = Vec::new();
    for i in indices {
        queries.push(Query {
            index: i,
            original: vec![B::from(i as u64), B::from((i * 3) as u64)],
            original_path: vec![],
            mask: E::zero(),
            mask_nonce: [0; MASK_NONCE_BYTES],
            mask_path: vec![],
            code_blind: E::zero(),
            code_blind_nonce: [0; MASK_NONCE_BYTES],
            code_blind_path: vec![],
        })
    }
    let positions = positions(&indices.into_iter().collect(), 6);
    let frontier = positions
        .iter()
        .map(|&(h, i)| levels[h][i])
        .collect::<Vec<_>>();
    let stats =
        authenticate_tree(&queries, Kind::Original, 6, &frontier, levels[6][0], None).unwrap();
    assert_eq!(stats.leaf_hashes, 6);
    assert_eq!(queries.len(), 7);
    let mut bad = frontier.clone();
    bad.reverse();
    assert!(authenticate_tree(&queries, Kind::Original, 6, &bad, levels[6][0], None).is_err());
    queries[4].original[0] += B::one();
    assert!(authenticate_tree(&queries, Kind::Original, 6, &frontier, levels[6][0], None).is_err());
}
#[test]
fn checked_conversion_refuses_corrupt_redundant_legacy_siblings() {
    let (roots, _, mut p) = fixture(E::zero());
    p.responses[0].queries[0].mask_path[14][0] ^= 1;
    assert!(from_legacy(&roots, &p).is_err());
}

#[test]
fn native_multiproof_preserves_legacy_expanded_budget_without_path_allocation() {
    let (roots, _, p) = fixture(E::zero());
    assert_eq!(
        legacy_expanded_len(&roots).unwrap(),
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p).unwrap()
    );
    let too_large = (0..MAX_ROOTS)
        .map(|i| Root {
            variables: MAX_VARIABLES,
            commitment: crate::hash_pcs::LigeroCommitment::with_hiding([i as u8 + 1; 32], true),
        })
        .collect::<Vec<_>>();
    assert_eq!(legacy_expanded_len(&too_large), Err(WireError::BadLength));
    // Shape-incomplete objects pin the admission check before loop allocation/
    // validation: without that guard the encoder returns NonCanonical instead.
    let data = super::super::Proof {
        responses: (0..MAX_ROOTS)
            .map(|_| Response {
                mask_root: [1; 32],
                blended: vec![],
                code_blind_root: [2; 32],
                code_test: vec![],
                queries: vec![],
            })
            .collect(),
    };
    let frontiers = (0..MAX_ROOTS)
        .map(|_| Frontiers {
            original: vec![],
            mask: vec![],
            code_blind: vec![],
        })
        .collect::<Vec<_>>();
    assert_eq!(
        encoded_len_parts(&too_large, &data, &frontiers),
        Err(WireError::BadLength)
    );
    assert_eq!(
        to_bytes_parts(&too_large, &data, &frontiers),
        Err(WireError::BadLength)
    );
    assert!(from_legacy(&too_large, &data).is_err());
    let mut frame = MAGIC.to_vec();
    wire::put_len(&mut frame, MAX_ROOTS);
    assert!(from_bytes(&too_large, &frame).is_err());
    assert!(
        verify_parts(
            &too_large,
            &[],
            E::zero(),
            CONTEXT,
            &data,
            &frontiers,
            &mut Transcript::new(LABEL)
        )
        .is_err()
    );
}
