//! Algebra and framing checks for the explicitly selected packed protocol.
#![cfg(test)]
use super::*;
use crate::adamw_gkr_encoding::extension_coefficients;
use crate::hash_pcs::LigeroCommitment;

fn root(tag: u8) -> Root {
    Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([tag; 32], true),
    }
}
fn proof(mask: u8) -> RelationProof {
    RelationProof {
        algebra: root(mask),
        additive: root(mask),
        mask_sum: E::zero(),
        mask_sum_open: pcs::Proof { responses: vec![] },
        sumcheck: sc::Proof { rounds: vec![] },
        masked_values: [E::zero(); 6],
        additive_at: E::zero(),
        terminal_open: pcs::Proof { responses: vec![] },
    }
}
fn relation() -> Relation {
    Relation::Tree {
        variables: 1,
        parent: LayerRoots {
            p: root(1),
            q: root(2),
        },
        child: LayerRoots {
            p: root(3),
            q: root(4),
        },
    }
}
fn evaluate(message: &[B], form: &Functional) -> E {
    let columns = form.column.len();
    form.row
        .iter()
        .enumerate()
        .map(|(row, &weight)| {
            weight
                * form
                    .column
                    .iter()
                    .enumerate()
                    .map(|(column, &w)| E::new(message[row * columns + column], B::zero()) * w)
                    .sum::<E>()
        })
        .sum()
}
#[test]
fn packed_forms_equal_independent_extension_inner_products_for_every_dimension() {
    let root = root(5);
    for n in 1..=23 {
        let count = packed_coefficient_count(n).unwrap();
        let values = (0..count)
            .map(|i| match i % 7 {
                0 => E::zero(),
                1 => E::one(),
                2 => E::new(-B::one(), -B::one()),
                3 => E::new(B::zero(), -B::one()),
                4 => E::new(-B::one(), B::zero()),
                _ => E::new(
                    B::from((i as u64).wrapping_mul(u64::MAX - 1)),
                    B::from((17 * i + 3) as u64),
                ),
            })
            .collect::<Vec<_>>();
        let physical =
            extension_coefficients::pack(&values, 1 << (pcs::MIN_VARIABLES - 1)).unwrap();
        for selection in 0..3 {
            let all = (0..count)
                .map(|i| {
                    if (selection == 0 && i >= ALGEBRA_COEFFICIENTS)
                        || (selection == 1 && i < ALGEBRA_COEFFICIENTS)
                    {
                        E::zero()
                    } else {
                        E::new(B::from((i + 1) as u64), B::from(u64::MAX - (i as u64)))
                    }
                })
                .collect::<Vec<_>>();
            let weights = packed_weights(
                n,
                &all[..ALGEBRA_COEFFICIENTS],
                &all[ALGEBRA_COEFFICIENTS..],
            )
            .unwrap();
            let form = masking::coefficient_form(&root, &weights).unwrap();
            assert_eq!(form.row.len(), 2);
            assert_eq!(
                evaluate(&physical, &form),
                values.iter().zip(&all).map(|(&v, &w)| v * w).sum::<E>()
            );
            let mut noisy = physical.clone();
            for row in 0..2 {
                for column in count..form.column.len() {
                    noisy[row * form.column.len() + column] = B::from((row + column + 13) as u64);
                }
            }
            assert_eq!(
                evaluate(&noisy, &form),
                evaluate(&physical, &form),
                "inactive columns have zero weights"
            );
        }
    }
    assert!(packed_coefficient_count(0).is_err());
    assert!(packed_coefficient_count(24).is_err());
    assert!(packed_weights(1, &[], &[E::zero(); 11]).is_err());
    assert!(packed_weights(1, &[E::zero(); 18], &[]).is_err());
}
#[test]
fn packed_forms_preserve_boolean_sum_and_joint_terminal_algebra() {
    let relation = relation();
    let mut p = proof(5);
    p.sumcheck.rounds = vec![vec![E::zero(); 10]];
    let r = [E::new(B::from(11u64), B::from(7u64))];
    let k = E::from(13u64);
    let (roots, forms) =
        terminal_forms_with_profile(&relation, &p, &r, k, MaskProfile::PackedV1).unwrap();
    assert_eq!(roots.len(), 5);
    assert_eq!(
        roots.last().unwrap().commitment.root,
        p.algebra.commitment.root
    );
    let mut separate = p.clone();
    separate.additive = root(6);
    let (_, reference) = terminal_forms(&relation, &separate, &r, k).unwrap();
    let a = &reference[reference.len() - 2];
    let g = &reference[reference.len() - 1];
    let joint = forms.last().unwrap();
    assert_eq!(a.row, joint.row);
    assert_eq!(g.row, joint.row);
    assert_eq!(&joint.column[..18], &a.column[..18]);
    assert_eq!(&joint.column[18..29], &g.column[..11]);
    assert!(joint.column[29..].iter().all(|x| x.is_zero()));
    let form = packed_mask_form(&p, 1).unwrap();
    assert!(form.column[..18].iter().all(|x| x.is_zero()));
    assert_eq!(
        &form.column[18..29],
        masking::additive_basis(1, DEGREE, None).unwrap().as_slice()
    );
}
#[test]
fn packed_layout_and_domain_are_verifier_owned_and_reject_source_aliases() {
    let relation = relation();
    let p = proof(5);
    let packed = relation_challenges_with_profile(
        &relation,
        &p,
        &mut Transcript::new(b"test-profile"),
        MaskProfile::PackedV1,
    )
    .unwrap();
    let separate =
        relation_challenges(&relation, &p, &mut Transcript::new(b"test-profile")).unwrap();
    assert_ne!(packed, separate);
    let mut bad = p.clone();
    bad.additive = root(6);
    assert!(
        relation_challenges_with_profile(
            &relation,
            &bad,
            &mut Transcript::new(b"test-profile"),
            MaskProfile::PackedV1
        )
        .is_err()
    );
    let aliased = proof(1);
    assert!(
        relation_challenges_with_profile(
            &relation,
            &aliased,
            &mut Transcript::new(b"test-profile"),
            MaskProfile::PackedV1
        )
        .is_err()
    );
    let mut other = p.clone();
    other.sumcheck.rounds = vec![vec![E::zero(); 10]];
    let mut bytes = Vec::new();
    put_relation_with_profile(
        &mut bytes,
        &other,
        PcsEncoding::CompactV4,
        MaskProfile::PackedV1,
    );
    // These checks stop on the verifier-owned header before any omitted fake
    // PCS proof is considered, so parser failure cannot mask an accepted layout.
    for offset in [8, 16, 24, 32] {
        let mut altered = bytes.clone();
        altered[offset] ^= 1;
        assert!(matches!(
            get_relation_with_profile(
                &mut Reader::new(&altered),
                1,
                6,
                PcsEncoding::CompactV4,
                MaskProfile::PackedV1
            ),
            Err(WireError::NonCanonical)
        ));
    }
    let mut altered = bytes;
    altered[0] ^= 1;
    assert!(matches!(
        get_relation_with_profile(
            &mut Reader::new(&altered),
            1,
            6,
            PcsEncoding::CompactV4,
            MaskProfile::PackedV1
        ),
        Err(WireError::BadFraming)
    ));
}
#[test]
fn packed_physical_inventory_rejects_cross_relation_aliases() {
    let a = [
        LayerRoots {
            p: root(1),
            q: root(2),
        },
        LayerRoots {
            p: root(3),
            q: root(4),
        },
    ];
    let b = [
        LayerRoots {
            p: root(6),
            q: root(7),
        },
        LayerRoots {
            p: root(8),
            q: root(9),
        },
    ];
    let mut relabelled = root(13);
    relabelled.variables += 1;
    assert!(
        validate_profile_roots(
            MaskProfile::PackedV1,
            &a,
            &b,
            &root(12),
            &proof(10),
            &[],
            &[],
            &[&root(13), &relabelled]
        )
        .is_err()
    );
    let initial = proof(10);
    let next = proof(11);
    assert!(
        validate_profile_roots(
            MaskProfile::PackedV1,
            &a,
            &b,
            &root(12),
            &initial,
            &[next.clone()],
            &[],
            &[&root(13)]
        )
        .is_ok()
    );
    assert!(
        validate_profile_roots(
            MaskProfile::PackedV1,
            &a,
            &b,
            &root(12),
            &initial,
            &[initial.clone()],
            &[],
            &[&root(13)]
        )
        .is_err()
    );
    assert!(
        validate_profile_roots(
            MaskProfile::PackedV1,
            &a,
            &b,
            &root(12),
            &proof(13),
            &[next],
            &[],
            &[&root(13)]
        )
        .is_err()
    );
}
