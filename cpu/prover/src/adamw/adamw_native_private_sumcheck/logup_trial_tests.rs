//! Differential tests against the retained serial mutable-callback prover.
//! All inputs and masks here are deterministic public test data, never proof RNG.
use super::*;
use crate::goldilocks::{Goldilocks as B, eq_weights};
use ark_ff::Field;
use zkml_reduction::adamw::adamw_logup_gkr::{self as shared, LayerRoots, Relation};
use zkml_reduction::adamw_native_private_pcs as pcs;
use zkml_reduction::hash_pcs::LigeroCommitment;

fn e(a: u64, b: u64) -> E {
    E::new(B::from(a), B::from(b))
}

fn dummy_root() -> pcs::Root {
    // Only Relation::evaluate and the real serializer use these public values.
    // They are not commitments/proofs and no PCS acceptance is claimed here.
    pcs::Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([41; 32], true),
    }
}

fn layers() -> LayerRoots {
    LayerRoots {
        p: dummy_root(),
        q: dummy_root(),
    }
}

fn tree_relation(variables: usize) -> Relation {
    Relation::Tree {
        variables,
        parent: layers(),
        child: layers(),
    }
}

fn root_relation() -> Relation {
    Relation::Root {
        witness: layers(),
        table: layers(),
        inverses: dummy_root(),
    }
}

fn public_coefficients(zero: bool) -> Vec<E> {
    (0..shared::ALGEBRA_COEFFICIENTS)
        .map(|i| {
            if zero {
                E::zero()
            } else {
                e((7 * i + 3) as u64, (11 * i + 5) as u64)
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
                (0..=shared::DEGREE)
                    .map(|j| e((17 * i + 3 * j + 7) as u64, (5 * i + 13 * j + 11) as u64))
                    .collect()
            })
            .collect(),
    }
}

fn valid_tables(relation: &Relation) -> Vec<Vec<E>> {
    let n = relation.variables();
    let length = 1usize << n;
    let mut tables: Vec<Vec<E>> = (0..6).map(|_| Vec::with_capacity(length)).collect();
    for i in 0..length {
        let v = match relation {
            Relation::Root { .. } => {
                let ratio = e(3, 5);
                let qw = e(7, 11);
                let qt = e(13, 17);
                [
                    ratio * qw,
                    qw,
                    ratio * qt,
                    qt,
                    qw.inverse().unwrap(),
                    qt.inverse().unwrap(),
                ]
            }
            Relation::Tree { variables, .. } => {
                // Zero-width views duplicate one constant row for their dummy bit.
                let i = if *variables == 0 { 0 } else { i };
                let pl = e((3 * i + 2) as u64, (5 * i + 7) as u64);
                let ql = e((7 * i + 11) as u64, (11 * i + 13) as u64);
                let pr = e((13 * i + 17) as u64, (17 * i + 19) as u64);
                let qr = e((19 * i + 23) as u64, (23 * i + 29) as u64);
                [pl * qr + pr * ql, ql * qr, pl, ql, pr, qr]
            }
        };
        assert_eq!(relation.evaluate(&v, e(31, 37)), E::zero());
        for (table, value) in tables.iter_mut().zip(v) {
            table.push(value);
        }
    }
    let tau: Vec<_> = (0..n)
        .map(|i| e((i + 41) as u64, (3 * i + 43) as u64))
        .collect();
    tables.push(eq_weights(&tau));
    tables
}

fn reference(
    relation: &Relation,
    lambda: E,
    coefficients: &[E],
    tables: Vec<Vec<E>>,
    mask: &AdditiveMask,
    transcript: &mut Transcript,
) -> (Proof, TerminalClaim) {
    let mut cache = OperandMaskCache::<6>::new(coefficients).unwrap();
    prove_folded(
        mask.boolean_cube_sum().unwrap(),
        Parameters {
            variables: relation.variables(),
            degree: shared::DEGREE,
        },
        b"exact-logup-trials",
        transcript,
        tables,
        mask,
        |v, first, _| {
            let offsets = cache.at(first);
            let masked = std::array::from_fn(|i| v[i] + offsets[i]);
            v[6] * relation.evaluate(&masked, lambda)
        },
    )
    .unwrap()
}

fn serialized_sumcheck_in_logup(proof: &Proof, compact: bool) -> Vec<u8> {
    let relation = shared::RelationProof {
        algebra: dummy_root(),
        additive: dummy_root(),
        mask_sum: E::zero(),
        mask_sum_open: pcs::Proof { responses: vec![] },
        sumcheck: proof.clone(),
        masked_values: [E::zero(); 6],
        additive_at: E::zero(),
        terminal_open: pcs::Proof { responses: vec![] },
    };
    let wrapper = shared::Proof {
        multiplicities: dummy_root(),
        witness_layers: vec![],
        table_layers: vec![],
        inverses: dummy_root(),
        root_relation: relation,
        witness_relations: vec![],
        table_relations: vec![],
        leaf_open: pcs::Proof { responses: vec![] },
    };
    if compact {
        shared::to_compact_bytes(&wrapper)
    } else {
        shared::to_bytes(&wrapper)
    }
}

fn exact_case(relation: Relation, zero_masks: bool, workers: usize) {
    let n = relation.variables();
    let inputs = valid_tables(&relation);
    let lambda = e(31, 37);
    let coefficients = public_coefficients(zero_masks);
    let mask = additive(n, zero_masks);
    let evaluator = LogupEvaluator::new(&relation, lambda, &coefficients).unwrap();
    let mut old_transcript = Transcript::new(b"exact-logup-trials-root");
    let old = reference(
        &relation,
        lambda,
        &coefficients,
        inputs.clone(),
        &mask,
        &mut old_transcript,
    );
    let old_next = challenge_goldilocks2(&mut old_transcript);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    let (new, new_next, counts) = pool.install(|| {
        reset_logup_trial_counts();
        let mut t = Transcript::new(b"exact-logup-trials-root");
        let result = prove_logup_folded(
            mask.boolean_cube_sum().unwrap(),
            Parameters {
                variables: n,
                degree: shared::DEGREE,
            },
            b"exact-logup-trials",
            &mut t,
            inputs,
            &mask,
            &evaluator,
        )
        .unwrap();
        (result, challenge_goldilocks2(&mut t), logup_trial_counts())
    });
    assert_eq!(
        new, old,
        "worker count {workers}, arity {n}, zero masks {zero_masks}"
    );
    assert_eq!(new_next, old_next);
    assert_eq!(
        serialized_sumcheck_in_logup(&new.0, false),
        serialized_sumcheck_in_logup(&old.0, false)
    );
    assert_eq!(
        serialized_sumcheck_in_logup(&new.0, true),
        serialized_sumcheck_in_logup(&old.0, true)
    );
    let expected_parallel = if workers > 1 {
        (0..n)
            .filter(|&round| (1usize << (n - round - 1)) >= LOGUP_PARALLEL_MIN_HALF)
            .count()
    } else {
        0
    };
    assert_eq!(counts, (expected_parallel, n - expected_parallel));
    assert!(new.1.point.iter().any(|x| !x.c1.is_zero()));
}

#[test]
fn logup_root_and_dummy_views_match_serial_messages_and_transcript() {
    for zero_masks in [false, true] {
        for workers in [1, 2, 4] {
            exact_case(root_relation(), zero_masks, workers);
            exact_case(tree_relation(0), zero_masks, workers);
            exact_case(tree_relation(3), zero_masks, workers);
        }
    }
}

#[test]
fn logup_parallel_threshold_and_larger_tables_match_serial_messages() {
    assert_eq!(LOGUP_PARALLEL_MIN_HALF, 256);
    // Powers of two immediately below/at/above the first-round dispatch boundary.
    for n in [8, 9, 10] {
        for zero_masks in [false, true] {
            for workers in [1, 2, 4] {
                exact_case(tree_relation(n), zero_masks, workers);
            }
        }
    }
}

#[test]
fn logup_fast_path_matches_naive_mle_callback_and_authenticates_terminal() {
    let relation = tree_relation(3);
    let n = relation.variables();
    let tables = valid_tables(&relation);
    let coefficients = public_coefficients(false);
    let mask = additive(n, false);
    let lambda = e(31, 37);
    let evaluator = LogupEvaluator::new(&relation, lambda, &coefficients).unwrap();
    let polynomial = |point: &[E]| {
        let first = point[0];
        let z = first * (first - E::one());
        let v = std::array::from_fn(|i| {
            crate::sumcheck_ext::eval_ext_mle(&tables[i], point)
                + z * (coefficients[3 * i]
                    + first * (coefficients[3 * i + 1] + first * coefficients[3 * i + 2]))
        });
        crate::sumcheck_ext::eval_ext_mle(&tables[6], point) * relation.evaluate(&v, lambda)
            + mask.evaluate(point).unwrap()
    };
    let p = Parameters {
        variables: n,
        degree: shared::DEGREE,
    };
    let claim = mask.boolean_cube_sum().unwrap();
    let mut expected_t = Transcript::new(b"naive-logup-root");
    let expected = crate::adamw_native_sumcheck::prove_claimed_callback(
        claim,
        p,
        b"naive-logup",
        &mut expected_t,
        polynomial,
    )
    .unwrap();
    let mut actual_t = Transcript::new(b"naive-logup-root");
    let actual = prove_logup_folded(
        claim,
        p,
        b"naive-logup",
        &mut actual_t,
        tables.clone(),
        &mask,
        &evaluator,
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
            &mut Transcript::new(b"naive-logup-root"),
        )
        .is_ok_and(|terminal| terminal.value == polynomial(&terminal.point))
    };
    assert!(accepts(&actual.0, b"naive-logup", claim));
    for (round, sample) in [(0, 0), (0, 9), (1, 4), (2, 1), (2, 9)] {
        let mut changed = actual.0.clone();
        changed.rounds[round][sample] += E::one();
        assert!(!accepts(&changed, b"naive-logup", claim));
    }
    assert!(!accepts(&actual.0, b"changed-context", claim));
    assert!(!accepts(&actual.0, b"naive-logup", claim + E::one()));
    let mut changed = actual.0.clone();
    changed.rounds.pop();
    assert!(!accepts(&changed, b"naive-logup", claim));
    let mut changed = actual.0.clone();
    changed.rounds[0].pop();
    assert!(!accepts(&changed, b"naive-logup", claim));
}

#[test]
fn logup_fast_path_keeps_claim_shape_context_mask_and_parameter_guards() {
    let relation = tree_relation(3);
    let coefficients = public_coefficients(false);
    let evaluator = LogupEvaluator::new(&relation, e(31, 37), &coefficients).unwrap();
    assert!(LogupEvaluator::new(&relation, e(31, 37), &coefficients[..17]).is_none());
    assert!(LogupEvaluator::new(&relation, e(31, 37), &[E::zero(); 19]).is_none());
    let p = Parameters {
        variables: 3,
        degree: shared::DEGREE,
    };
    let tables = valid_tables(&relation);
    let mask = additive(3, false);
    let claim = mask.boolean_cube_sum().unwrap();
    let run = |claim, p, context: &[u8], tables, mask: &AdditiveMask| {
        prove_logup_folded(
            claim,
            p,
            context,
            &mut Transcript::new(b"guard-root"),
            tables,
            mask,
            &evaluator,
        )
        .err()
    };
    assert_eq!(
        run(claim + E::one(), p, b"valid", tables.clone(), &mask),
        Some(ProverError::ClaimMismatch)
    );
    assert!(
        run(
            claim,
            Parameters { degree: 8, ..p },
            b"valid",
            tables.clone(),
            &mask
        )
        .is_some()
    );
    assert!(
        run(
            claim,
            Parameters { variables: 2, ..p },
            b"valid",
            tables.clone(),
            &mask
        )
        .is_some()
    );
    assert!(
        run(
            claim,
            Parameters { variables: 24, ..p },
            b"valid",
            tables.clone(),
            &mask
        )
        .is_some()
    );
    assert!(run(claim, p, &[0; 4097], tables.clone(), &mask).is_some());
    assert!(run(claim, p, b"valid", vec![], &mask).is_some());
    assert!(run(claim, p, b"valid", tables[..6].to_vec(), &mask).is_some());
    let mut too_many = tables.clone();
    too_many.push(tables[0].clone());
    assert!(run(claim, p, b"valid", too_many, &mask).is_some());
    let mut short = tables.clone();
    short[0].pop();
    assert!(run(claim, p, b"valid", short, &mask).is_some());
    assert!(run(claim, p, b"valid", tables.clone(), &additive(2, false)).is_some());
    let mut long_mask = mask.clone();
    long_mask.coefficients[0].push(E::one());
    assert!(run(claim, p, b"valid", tables, &long_mask).is_some());
}

#[test]
fn generic_mutable_callback_keeps_serial_invocation_order_and_values() {
    let n = 3;
    let degree = 2;
    let tables: Vec<Vec<E>> = (0..2)
        .map(|j| {
            (0..1usize << n)
                .map(|i| e((3 * i + j + 2) as u64, (5 * i + 7 * j + 11) as u64))
                .collect()
        })
        .collect();
    let claim = tables[0]
        .iter()
        .zip(&tables[1])
        .map(|(a, b)| *a * b)
        .sum::<E>();
    let mut actual_trace = Vec::new();
    let (_, terminal) = prove_folded(
        claim,
        Parameters {
            variables: n,
            degree,
        },
        b"stateful-callback-order",
        &mut Transcript::new(b"stateful-root"),
        tables.clone(),
        &AdditiveMask::zero(n).unwrap(),
        |v, first, last| {
            actual_trace.push((v.to_vec(), first, last));
            v[0] * v[1]
        },
    )
    .unwrap();
    let mut expected_trace = Vec::new();
    for cell in 0..1usize << n {
        expected_trace.push((
            tables.iter().map(|t| t[cell]).collect(),
            E::from((cell & 1) as u64),
            E::from(((cell >> (n - 1)) & 1) as u64),
        ));
    }
    let mut folded = tables;
    for round in 0..n {
        let remaining = n - round - 1;
        let half = folded[0].len() / 2;
        for sample in 0..=degree {
            let trial = E::from(sample as u64);
            let first = if round == 0 { trial } else { terminal.point[0] };
            for tail in 0..half {
                let values = folded
                    .iter()
                    .map(|t| t[2 * tail] + trial * (t[2 * tail + 1] - t[2 * tail]))
                    .collect();
                let last = if remaining == 0 {
                    trial
                } else {
                    E::from(((tail >> (remaining - 1)) & 1) as u64)
                };
                expected_trace.push((values, first, last));
            }
        }
        for table in &mut folded {
            *table = table
                .chunks_exact(2)
                .map(|pair| pair[0] + terminal.point[round] * (pair[1] - pair[0]))
                .collect();
        }
    }
    expected_trace.push((
        folded.iter().map(|t| t[0]).collect(),
        terminal.point[0],
        terminal.point[n - 1],
    ));
    assert_eq!(actual_trace, expected_trace);
    assert_eq!(
        actual_trace.len(),
        (1usize << n) + (degree + 1) * ((1usize << n) - 1) + 1
    );
}
