//! Fixed public fixtures only; none of these deterministic masks enter proofs.
use super::*;
use crate::goldilocks::{Goldilocks as B, eq_weights};
use ark_ff::Field;
use std::sync::atomic::{AtomicUsize, Ordering};
use zkml_reduction::{adamw_native_private_pcs as pcs, adamw_pcs_wire::PcsEncoding};

fn e(a: u64, b: u64) -> E {
    E::new(B::from(a), B::from(b))
}
fn alpha() -> E {
    e(101, 107)
}
fn rho() -> E {
    e(29, 31)
}

#[derive(Clone, Copy, Debug)]
enum Relation {
    Byte,
    IndexedQuery,
    IndexedTable,
}
impl Relation {
    fn indexed(self) -> bool {
        !matches!(self, Self::Byte)
    }
}
fn coefficients(zero: bool) -> Vec<E> {
    (0..6)
        .map(|i| {
            if zero {
                E::zero()
            } else {
                e(7 * i + 3, 11 * i + 5)
            }
        })
        .collect()
}
fn additive(n: usize, zero: bool) -> AdditiveMask {
    if zero {
        return AdditiveMask::zero(n).unwrap();
    }
    AdditiveMask {
        constant: e(19, 23),
        coefficients: (0..n)
            .map(|i| {
                (0..=9)
                    .map(|j| e((17 * i + 3 * j + 7) as u64, (5 * i + 13 * j + 11) as u64))
                    .collect()
            })
            .collect(),
    }
}
fn valid_tables(relation: Relation, logical: usize) -> Vec<Vec<E>> {
    let n = logical.max(1);
    let length = 1usize << n;
    let mut values = Vec::with_capacity(length);
    let mut inverses = Vec::with_capacity(length);
    let mut ids = Vec::with_capacity(length);
    let mut counts = Vec::with_capacity(length);
    for i in 0..length {
        // A zero-width source is duplicated for its existing dummy variable.
        let i = if logical == 0 { 0 } else { i };
        let value = E::from(((17 * i + 3) % 256) as u64);
        let id = E::from(((7 * i + 2) % length) as u64);
        let count = if matches!(relation, Relation::IndexedTable) {
            E::from((i % 4) as u64)
        } else {
            E::one()
        };
        let denominator = if relation.indexed() {
            alpha() - rho() * id - value
        } else {
            alpha() - value
        };
        values.push(value);
        inverses.push(count * denominator.inverse().unwrap());
        ids.push(id);
        counts.push(count);
    }
    let tau: Vec<_> = (0..n)
        .map(|i| e((i + 41) as u64, (3 * i + 43) as u64))
        .collect();
    let mut result = vec![values, inverses, eq_weights(&tau)];
    if relation.indexed() {
        result.extend([ids, counts]);
    }
    result
}
fn polynomial(relation: Relation, a: &[E], v: &[E], first: E) -> E {
    // Independent literal reference to the original constructors' callbacks.
    let z = first * (first - E::one());
    let q = v[0] + z * (a[0] + first * (a[1] + first * a[2]));
    let i = v[1] + z * (a[3] + first * (a[4] + first * a[5]));
    if relation.indexed() {
        v[2] * ((alpha() - rho() * v[3] - q) * i - v[4])
    } else {
        v[2] * ((alpha() - q) * i - E::one())
    }
}
fn run(
    relation: Relation,
    execution: InverseProverExecution,
    claim: E,
    p: Parameters,
    tables: Vec<Vec<E>>,
    mask: &AdditiveMask,
    a: &[E],
    t: &mut Transcript,
) -> Result<(Proof, TerminalClaim), ProverError> {
    if relation.indexed() {
        prove_indexed_inverse_folded(
            execution,
            claim,
            p,
            b"exact-inverse-trials",
            t,
            tables,
            mask,
            alpha(),
            rho(),
            a,
        )
    } else {
        prove_byte_inverse_folded(
            execution,
            claim,
            p,
            b"exact-inverse-trials",
            t,
            tables,
            mask,
            alpha(),
            a,
        )
    }
}
fn serialized_sumcheck(
    relation: Relation,
    proof: &Proof,
    n: usize,
    encoding: PcsEncoding,
) -> Vec<u8> {
    // These are serializer fixtures, not commitments or accepted PCS proofs.
    let root = || pcs::Root {
        variables: pcs::MIN_VARIABLES,
        commitment: zkml_reduction::hash_pcs::LigeroCommitment::with_hiding([41; 32], true),
    };
    let opening = || pcs::Proof { responses: vec![] };
    if relation.indexed() {
        use zkml_reduction::adamw::adamw_committed_inverse_wire_logup as shared;
        let relation = shared::RelationProof {
            inverse: root(),
            mask: root(),
            mask_sum: E::zero(),
            mask_open: opening(),
            sumcheck: proof.clone(),
            masked_value: E::zero(),
            masked_inverse: E::zero(),
            additive_at: E::zero(),
            terminal_open: opening(),
        };
        shared::to_bytes(
            &shared::Proof {
                table_variables: n,
                query_variables: n,
                query: relation.clone(),
                table: relation,
                balance_open: opening(),
            },
            encoding,
        )
    } else {
        use zkml_reduction::adamw::adamw_committed_inverse_logup as shared;
        shared::to_bytes(
            &shared::Proof {
                multiplicities: root(),
                inverses: root(),
                mask: root(),
                mask_sum: E::zero(),
                mask_sum_open: opening(),
                sumcheck: proof.clone(),
                masked_query: E::zero(),
                masked_inverse: E::zero(),
                additive_at: E::zero(),
                terminal_open: opening(),
                balance_open: opening(),
            },
            encoding,
        )
    }
}
fn exact_case(relation: Relation, logical: usize, zero_masks: bool, workers: usize) {
    let n = logical.max(1);
    let p = Parameters {
        variables: n,
        degree: 9,
    };
    let tables = valid_tables(relation, logical);
    let mask = additive(n, zero_masks);
    let a = coefficients(zero_masks);
    let claim = mask.boolean_cube_sum().unwrap();
    let mut reference_t = Transcript::new(b"exact-inverse-trials-root");
    let reference = prove_folded(
        claim,
        p,
        b"exact-inverse-trials",
        &mut reference_t,
        tables.clone(),
        &mask,
        |v, first, _| polynomial(relation, &a, v, first),
    )
    .unwrap();
    let reference_next = challenge_goldilocks2(&mut reference_t);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    for execution in [
        InverseProverExecution::Generic,
        InverseProverExecution::Prepared,
    ] {
        let (actual, next) = pool.install(|| {
            let mut t = Transcript::new(b"exact-inverse-trials-root");
            let actual = run(
                relation,
                execution,
                claim,
                p,
                tables.clone(),
                &mask,
                &a,
                &mut t,
            )
            .unwrap();
            (actual, challenge_goldilocks2(&mut t))
        });
        assert_eq!(
            actual.0.rounds, reference.0.rounds,
            "{relation:?}, n={n}, {execution:?}, workers={workers}, zero={zero_masks}"
        );
        assert_eq!(actual.1, reference.1);
        assert_eq!(next, reference_next);
        for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
            assert_eq!(
                serialized_sumcheck(relation, &actual.0, n, encoding),
                serialized_sumcheck(relation, &reference.0, n, encoding)
            );
        }
        assert!(actual.1.point.iter().any(|x| !x.c1.is_zero()));
    }
}

#[test]
fn inverse_byte_indexed_and_weighted_table_dummy_tiny_multirow_match_every_message() {
    for relation in [
        Relation::Byte,
        Relation::IndexedQuery,
        Relation::IndexedTable,
    ] {
        for logical in [0, 1, 3] {
            for zero_masks in [false, true] {
                for workers in [1, 2, 4] {
                    exact_case(relation, logical, zero_masks, workers);
                }
            }
        }
    }
}

#[test]
fn inverse_parallel_threshold_below_at_above_matches_every_message() {
    assert_eq!(INVERSE_PARALLEL_MIN_HALF, 256);
    for workers in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            for half in [128, 256, 512] {
                assert_eq!(parallel_trials(half), half >= 256 && workers > 1);
            }
        });
        for relation in [
            Relation::Byte,
            Relation::IndexedQuery,
            Relation::IndexedTable,
        ] {
            for n in [8, 9, 10] {
                for zero_masks in [false, true] {
                    exact_case(relation, n, zero_masks, workers);
                }
            }
        }
    }
}

#[test]
fn inverse_prepared_offsets_match_original_polynomials_and_boolean_zeros() {
    for zero in [false, true] {
        let a = coefficients(zero);
        let masks = OperandMasks::new(&a).unwrap();
        for x in [E::zero(), E::one(), e(13, 17), e(19, 23)] {
            let expected =
                std::array::from_fn(|slot| x * (x - E::one()) * coefficient(&a, slot, x));
            assert_eq!(masks.at(x), expected);
        }
        assert!(OperandMasks::new(&a[..5]).is_err());
        assert!(OperandMasks::new(&[E::zero(); 7]).is_err());
    }
}

#[test]
fn inverse_prepared_matches_naive_mle_callback_and_terminal_authentication() {
    for relation in [
        Relation::Byte,
        Relation::IndexedQuery,
        Relation::IndexedTable,
    ] {
        let p = Parameters {
            variables: 3,
            degree: 9,
        };
        let tables = valid_tables(relation, 3);
        let a = coefficients(false);
        let mask = additive(3, false);
        let claim = mask.boolean_cube_sum().unwrap();
        let polynomial = |point: &[E]| {
            let v: Vec<_> = tables
                .iter()
                .map(|table| crate::sumcheck_ext::eval_ext_mle(table, point))
                .collect();
            polynomial(relation, &a, &v, point[0]) + mask.evaluate(point).unwrap()
        };
        let mut expected_t = Transcript::new(b"exact-inverse-trials-root");
        let expected = crate::adamw_native_sumcheck::prove_claimed_callback(
            claim,
            p,
            b"exact-inverse-trials",
            &mut expected_t,
            polynomial,
        )
        .unwrap();
        let mut actual_t = Transcript::new(b"exact-inverse-trials-root");
        let actual = run(
            relation,
            InverseProverExecution::Prepared,
            claim,
            p,
            tables.clone(),
            &mask,
            &a,
            &mut actual_t,
        )
        .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(
            challenge_goldilocks2(&mut actual_t),
            challenge_goldilocks2(&mut expected_t)
        );
        let accepts = |proof: &Proof, context: &[u8], sum: E| {
            crate::adamw_native_sumcheck::verify(
                sum,
                p,
                context,
                proof,
                &mut Transcript::new(b"exact-inverse-trials-root"),
            )
            .is_ok_and(|terminal| terminal.value == polynomial(&terminal.point))
        };
        assert!(accepts(&actual.0, b"exact-inverse-trials", claim));
        for (round, sample) in [(0, 0), (0, 9), (1, 4), (2, 1), (2, 9)] {
            let mut changed = actual.0.clone();
            changed.rounds[round][sample] += E::one();
            assert!(!accepts(&changed, b"exact-inverse-trials", claim));
        }
        assert!(!accepts(&actual.0, b"changed-context", claim));
        assert!(!accepts(
            &actual.0,
            b"exact-inverse-trials",
            claim + E::one()
        ));
        let mut changed = actual.0.clone();
        changed.rounds.pop();
        assert!(!accepts(&changed, b"exact-inverse-trials", claim));
        let mut changed = actual.0.clone();
        changed.rounds[0].pop();
        assert!(!accepts(&changed, b"exact-inverse-trials", claim));
    }
}

#[test]
fn inverse_execution_choices_keep_initial_claim_and_shape_refusals() {
    for relation in [
        Relation::Byte,
        Relation::IndexedQuery,
        Relation::IndexedTable,
    ] {
        let p = Parameters {
            variables: 3,
            degree: 9,
        };
        let tables = valid_tables(relation, 3);
        let mask = additive(3, false);
        let a = coefficients(false);
        let claim = mask.boolean_cube_sum().unwrap();
        for execution in [
            InverseProverExecution::Generic,
            InverseProverExecution::Prepared,
        ] {
            let check = |claim, p, context: &[u8], tables, mask: &AdditiveMask, a: &[E]| {
                let mut t = Transcript::new(b"shape-guard");
                let result = if relation.indexed() {
                    prove_indexed_inverse_folded(
                        execution,
                        claim,
                        p,
                        context,
                        &mut t,
                        tables,
                        mask,
                        alpha(),
                        rho(),
                        a,
                    )
                } else {
                    prove_byte_inverse_folded(
                        execution,
                        claim,
                        p,
                        context,
                        &mut t,
                        tables,
                        mask,
                        alpha(),
                        a,
                    )
                };
                assert_eq!(
                    challenge_goldilocks2(&mut t),
                    challenge_goldilocks2(&mut Transcript::new(b"shape-guard"))
                );
                result.err()
            };
            assert_eq!(
                check(claim + E::one(), p, b"valid", tables.clone(), &mask, &a),
                Some(ProverError::ClaimMismatch)
            );
            for invalid in [
                Parameters { variables: 2, ..p },
                Parameters { variables: 24, ..p },
                Parameters { degree: 8, ..p },
            ] {
                assert!(check(claim, invalid, b"valid", tables.clone(), &mask, &a).is_some());
            }
            assert!(check(claim, p, &[0; 4097], tables.clone(), &mask, &a).is_some());
            assert!(check(claim, p, b"valid", vec![], &mask, &a).is_some());
            assert!(
                check(
                    claim,
                    p,
                    b"valid",
                    tables[..tables.len() - 1].to_vec(),
                    &mask,
                    &a
                )
                .is_some()
            );
            let mut extra = tables.clone();
            extra.push(tables[0].clone());
            assert!(check(claim, p, b"valid", extra, &mask, &a).is_some());
            let mut short = tables.clone();
            short[0].pop();
            assert!(check(claim, p, b"valid", short, &mask, &a).is_some());
            assert!(check(claim, p, b"valid", tables.clone(), &additive(2, false), &a).is_some());
            let mut long_mask = mask.clone();
            long_mask.coefficients[0].push(E::one());
            assert!(check(claim, p, b"valid", tables.clone(), &long_mask, &a).is_some());
            assert!(check(claim, p, b"valid", tables.clone(), &mask, &a[..5]).is_some());
        }
    }
}

#[test]
fn reusable_prepared_evaluator_preserves_first_last_and_prepares_once_per_trial() {
    struct Evaluator {
        preparations: AtomicUsize,
    }
    impl PreparedEvaluator<2> for Evaluator {
        type Trial = E;
        fn prepare(&self, first: E) -> E {
            self.preparations.fetch_add(1, Ordering::Relaxed);
            first
        }
        fn evaluate(&self, v: &[E; 2], first: &E, last: E) -> E {
            v[0] * v[1] + first.pow([4]) * (v[0] + last.pow([3]))
        }
    }
    for n in [0, 1, 3, 9] {
        let tables: Vec<Vec<E>> = (0..2)
            .map(|j| {
                (0..1usize << n)
                    .map(|i| e((3 * i + j + 2) as u64, (5 * i + 7 * j + 11) as u64))
                    .collect()
            })
            .collect();
        let mask = additive(n, false);
        let evaluator = Evaluator {
            preparations: AtomicUsize::new(0),
        };
        let poly =
            |v: &[E], first: E, last: E| v[0] * v[1] + first.pow([4]) * (v[0] + last.pow([3]));
        let claim = initial_sum(&tables, n, &mask, &mut |v, f, l| poly(v, f, l)).unwrap();
        let p = Parameters {
            variables: n,
            degree: 9,
        };
        let mut old_t = Transcript::new(b"first-last");
        let old = prove_folded(
            claim,
            p,
            b"first-last",
            &mut old_t,
            tables.clone(),
            &mask,
            poly,
        )
        .unwrap();
        let mut new_t = Transcript::new(b"first-last");
        let new = prove_prepared_folded(
            claim,
            p,
            b"first-last",
            &mut new_t,
            tables,
            &mask,
            &evaluator,
        )
        .unwrap();
        assert_eq!(new, old);
        assert_eq!(
            challenge_goldilocks2(&mut new_t),
            challenge_goldilocks2(&mut old_t)
        );
        // Two Boolean preparations, ten per round, one terminal preparation.
        assert_eq!(
            evaluator.preparations.load(Ordering::Relaxed),
            2 + 10 * n + 1
        );
    }
}

#[test]
fn reusable_prepared_evaluator_retains_terminal_degree_refusal_and_error_transcript() {
    struct AboveDegree;
    impl PreparedEvaluator<1> for AboveDegree {
        type Trial = E;
        fn prepare(&self, first: E) -> E {
            first
        }
        fn evaluate(&self, _: &[E; 1], first: &E, _: E) -> E {
            *first * (*first - E::one())
        }
    }
    let p = Parameters {
        variables: 1,
        degree: 0,
    };
    let mask = AdditiveMask::zero(1).unwrap();
    let tables = vec![vec![E::zero(); 2]];
    let mut old_t = Transcript::new(b"degree-refusal");
    let old = prove_folded(
        E::zero(),
        p,
        b"degree-refusal",
        &mut old_t,
        tables.clone(),
        &mask,
        |_, first, _| first * (first - E::one()),
    );
    let mut new_t = Transcript::new(b"degree-refusal");
    let new = prove_prepared_folded(
        E::zero(),
        p,
        b"degree-refusal",
        &mut new_t,
        tables,
        &mask,
        &AboveDegree,
    );
    assert_eq!(old.err(), Some(ProverError::DegreeMismatch));
    assert_eq!(new.err(), Some(ProverError::DegreeMismatch));
    assert_eq!(
        challenge_goldilocks2(&mut new_t),
        challenge_goldilocks2(&mut old_t)
    );
}
