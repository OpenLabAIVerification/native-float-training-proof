//! Real-Keccak regression for a malformed committed RS row. No simulator,
//! honest commitment factory, or programmable oracle is used in this test.
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::adamw_pcs_wire as wire;
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, lift};
use crate::hash_pcs::{LigeroCommitment, challenge_index, hash_col, hash_pair, verify_path};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
type Digest = [u8; 32];
fn tree(mut leaves: Vec<Digest>) -> Vec<Vec<Digest>> {
    let mut levels = vec![leaves.clone()];
    while leaves.len() > 1 {
        leaves = leaves
            .chunks_exact(2)
            .map(|v| hash_pair(&v[0], &v[1]))
            .collect();
        levels.push(leaves.clone());
    }
    levels
}
fn path(levels: &[Vec<Digest>], mut index: usize) -> Vec<Digest> {
    levels[..levels.len() - 1]
        .iter()
        .map(|level| {
            let sibling = level[index ^ 1];
            index >>= 1;
            sibling
        })
        .collect()
}
fn constant_tree(leaf: Digest, depth: usize) -> (Digest, Vec<Digest>) {
    let mut value = leaf;
    let mut siblings = Vec::with_capacity(depth);
    for _ in 0..depth {
        siblings.push(value);
        value = hash_pair(&value, &value);
    }
    (value, siblings)
}
#[test]
fn malformed_committed_codeword_passes_old_functional_checks_but_is_rejected() {
    const LABEL: &[u8] = b"native-malicious-root-real-keccak";
    let placeholder = Root {
        commitment: LigeroCommitment::with_hiding([0; 32], true),
        variables: pcs::MIN_VARIABLES,
    };
    let (rows, columns, encoded, pad) = pcs::geometry(&placeholder).unwrap();
    assert_eq!(rows, 2);
    let dimension = columns + pad;
    let domain = Radix2EvaluationDomain::<B>::new(encoded).unwrap();
    // X^K is outside degree<K and differs from any legal row on at least N-K
    // coordinates, more than the native proximity radius. It is nonzero at
    // every FFT-domain point, making the regression independent of query luck.
    let c0: Vec<B> = (0..encoded)
        .map(|j| domain.element(j).pow([dimension as u64]))
        .collect();
    assert!(c0.iter().all(|x| !x.is_zero()));
    let parameters =
        crate::adamw_native_soundness::CodeParameters::new(columns, pad, pcs::QUERIES).unwrap();
    assert!(encoded - dimension > parameters.error_columns);
    let original_tree = tree(c0.iter().map(|x| hash_col(&[*x, B::zero()])).collect());
    let root = Root {
        commitment: LigeroCommitment::with_hiding(original_tree.last().unwrap()[0], true),
        variables: pcs::MIN_VARIABLES,
    };
    let depth = encoded.trailing_zeros() as usize;
    // Soundness must hold even for adversarial, non-random mask choices.
    let mask_nonce = [1; pcs::MASK_NONCE_BYTES];
    let blind_nonce = [2; pcs::MASK_NONCE_BYTES];
    let (mask_root, mask_path) =
        constant_tree(pcs::hash_private_mask_leaf(&E::zero(), &mask_nonce), depth);
    let (blind_root, blind_path) =
        constant_tree(pcs::hash_private_mask_leaf(&E::zero(), &blind_nonce), depth);
    let mut column = vec![E::zero(); columns];
    column[0] = E::one();
    let roots = [root];
    let forms = [Functional {
        row: vec![E::zero(); rows],
        column,
    }];
    let context = b"outside-degree-bound-with-zero-selected-functional";
    let mut pt = Transcript::new(LABEL);
    pcs::bind_statement(&roots, &forms, E::zero(), context, &mut pt).unwrap();
    let (rho, alpha) = pcs::bind_masks(&[mask_root], &[blind_root], &roots, &mut pt).unwrap();
    assert!(
        !alpha[0][0].is_zero(),
        "fixed regression coefficient unexpectedly zero"
    );
    let mut responses = vec![pcs::Response {
        mask_root,
        blended: vec![E::zero(); dimension],
        code_blind_root: blind_root,
        code_test: vec![E::zero(); dimension],
        queries: vec![],
    }];
    pcs::bind_responses(&responses, &mut pt);
    for _ in 0..pcs::QUERIES {
        let index = challenge_index::<B>(&mut pt, encoded);
        let original = vec![c0[index], B::zero()];
        let original_path = path(&original_tree, index);
        assert!(verify_path(
            hash_col(&original),
            index,
            &original_path,
            &roots[0].commitment.root
        ));
        assert!(verify_path(
            pcs::hash_private_mask_leaf(&E::zero(), &mask_nonce),
            index,
            &mask_path,
            &mask_root
        ));
        assert!(verify_path(
            pcs::hash_private_mask_leaf(&E::zero(), &blind_nonce),
            index,
            &blind_path,
            &blind_root
        ));
        let selected: E = forms[0]
            .row
            .iter()
            .zip(&original)
            .map(|(a, b)| *a * lift(*b))
            .sum();
        assert_eq!(rho * selected, E::zero());
        assert!(!(alpha[0][0] * lift(c0[index])).is_zero());
        responses[0].queries.push(pcs::Query {
            index,
            original,
            original_path,
            mask: E::zero(),
            mask_nonce,
            mask_path: mask_path.clone(),
            code_blind: E::zero(),
            code_blind_nonce: blind_nonce,
            code_blind_path: blind_path.clone(),
        });
    }
    let proof = pcs::Proof { responses };
    let bytes = wire::joint_to_bytes(&proof);
    let decoded = wire::joint_from_bytes(&bytes, 1).unwrap();
    assert_eq!(wire::joint_to_bytes(&decoded), bytes);
    assert_eq!(
        pcs::verify(
            &roots,
            &forms,
            E::zero(),
            context,
            &decoded,
            &mut Transcript::new(LABEL)
        ),
        Err(pcs::Error::Encoding)
    );
    println!(
        "MALICIOUS_RS_ROOT canonical_bytes={} original_degree={} allowed_degree_lt={} all_legacy_functional_checks_pass=true new_independent_row_test_rejected=true real_keccak=true",
        bytes.len(),
        dimension,
        dimension
    );
}
