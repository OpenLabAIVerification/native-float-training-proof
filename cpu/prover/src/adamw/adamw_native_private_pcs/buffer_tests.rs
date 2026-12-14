use super::*;
use ark_ff::One;

fn e(a: u64, b: u64) -> E {
    E::new(B::from(a), B::from(b))
}
fn fixture_value(i: usize, lane: usize) -> B {
    match (i + lane) % 7 {
        0 => B::zero(),
        1 => B::one(),
        2 => -B::one(),
        _ => B::from(
            (i as u64)
                .wrapping_mul(0xffff_ffff)
                .wrapping_add(lane as u64 + 17),
        ),
    }
}
fn weight(i: usize) -> E {
    match i % 5 {
        0 => E::zero(),
        1 => E::one(),
        2 => -E::one(),
        _ => E::new(fixture_value(i, 3), fixture_value(i + 1, 5)),
    }
}

// Independent literal copies of the baseline loops. They intentionally keep
// the old allocation/copying behavior, not calls back into the new helpers.
fn old_message(input: &Rows<'_>, weights: &[E]) -> Vec<E> {
    let mut out = vec![E::zero(); input.columns + input.pad];
    for row in 0..input.rows {
        for col in 0..input.columns {
            out[col] += weights[row] * lift(input.message[row * input.columns + col]);
        }
        for col in 0..input.pad {
            out[input.columns + col] += weights[row] * lift(input.padding[row * input.pad + col]);
        }
    }
    out
}
fn old_code_test(input: &Rows<'_>, weights: &[E], mask: &[E], blinder: &[E]) -> Vec<E> {
    let mut v = blinder.to_vec();
    for j in 0..v.len() {
        v[j] += weights[input.rows] * mask[j];
    }
    for row in 0..input.rows {
        for j in 0..input.columns {
            v[j] += weights[row] * lift(input.message[row * input.columns + j]);
        }
        for j in 0..input.pad {
            v[input.columns + j] += weights[row] * lift(input.padding[row * input.pad + j]);
        }
    }
    v
}
fn old_tree(mut level: Vec<[u8; 32]>) -> Vec<Vec<[u8; 32]>> {
    let mut levels = vec![level.clone()];
    while level.len() > 1 {
        level = level
            .chunks_exact(2)
            .map(|p| hash_pair(&p[0], &p[1]))
            .collect();
        levels.push(level.clone());
    }
    levels
}
fn old_path(levels: &[Vec<[u8; 32]>], mut i: usize) -> Vec<[u8; 32]> {
    levels[..levels.len() - 1]
        .iter()
        .map(|level| {
            let sibling = level[i ^ 1];
            i >>= 1;
            sibling
        })
        .collect()
}

#[test]
fn moved_merkle_levels_and_every_path_match_baseline() {
    for workers in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        for count in [0, 1, 2, 4, 8, 32, 512, 1024, 2048] {
            let leaves: Vec<[u8; 32]> = (0..count)
                .map(|i| {
                    let mut bytes = [0; 32];
                    bytes[..8].copy_from_slice(&(i as u64).to_le_bytes());
                    bytes[8..16].copy_from_slice(&(i as u64 * 97 + 11).to_le_bytes());
                    bytes[31] = 29;
                    bytes
                })
                .collect();
            let expected = old_tree(leaves.clone());
            let original_ptr = leaves.as_ptr();
            let levels = pool.install(|| tree(leaves));
            assert_eq!(levels, expected, "count={count}, workers={workers}");
            assert_eq!(
                levels[0].as_ptr(),
                original_ptr,
                "leaf allocation was copied"
            );
            for i in 0..count {
                assert_eq!(path(&levels, i), old_path(&expected, i));
                let mut node = levels[0][i];
                let mut index = i;
                for sibling in path(&levels, i) {
                    node = if index & 1 == 0 {
                        hash_pair(&node, &sibling)
                    } else {
                        hash_pair(&sibling, &node)
                    };
                    index >>= 1;
                }
                assert_eq!(node, levels.last().unwrap()[0]);
            }
        }
    }
}

#[test]
fn indexed_vector_batches_match_baseline_and_reuse_blinder_allocations() {
    let shapes = [
        (1, 1, 0),
        (2, 3, 1),
        (4, 7, 5),
        (3, 513, 17),
        (2, 1024, 0),
        (8, 11, 7),
        (16, 19, 13),
    ];
    let messages: Vec<Vec<B>> = shapes
        .iter()
        .enumerate()
        .map(|(lane, &(r, c, _))| (0..r * c).map(|i| fixture_value(i, lane)).collect())
        .collect();
    let pads: Vec<Vec<B>> = shapes
        .iter()
        .enumerate()
        .map(|(lane, &(r, _, p))| (0..r * p).map(|i| fixture_value(i, lane + 7)).collect())
        .collect();
    let inputs: Vec<_> = shapes
        .iter()
        .enumerate()
        .map(|(i, &(r, c, p))| Rows::new(&messages[i], &pads[i], r, c, p).unwrap())
        .collect();
    let forms: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, r)| Functional {
            row: (0..r.rows).map(|j| weight(i + j)).collect(),
            column: (0..r.length()).map(|j| weight(i + j + 3)).collect(),
        })
        .collect();
    let mixing: Vec<Vec<E>> = inputs
        .iter()
        .enumerate()
        .map(|(i, r)| (0..=r.rows).map(|j| weight(3 * i + j + 2)).collect())
        .collect();
    let masks: Vec<Vec<E>> = inputs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            (0..r.length())
                .map(|j| e((i + j + 7) as u64, (j * 13 + i + 5) as u64))
                .collect()
        })
        .collect();
    let blinders: Vec<Vec<E>> = inputs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            (0..r.length())
                .map(|j| e((i * 19 + j + 3) as u64, (j * 17 + i + 11) as u64))
                .collect()
        })
        .collect();
    let expected_messages: Vec<_> = inputs
        .iter()
        .zip(&forms)
        .map(|(r, f)| old_message(r, &f.row))
        .collect();
    let expected_tests: Vec<_> = (0..inputs.len())
        .map(|i| old_code_test(&inputs[i], &mixing[i], &masks[i], &blinders[i]))
        .collect();
    for count in [1, 2, 7] {
        for workers in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let owned = blinders[..count].to_vec();
            let pointers: Vec<_> = owned.iter().map(|v| v.as_ptr() as usize).collect();
            let (got_messages, got_tests, counts) = pool.install(|| {
                reset_batch_counts();
                let m = combined_messages(&inputs[..count], &forms[..count]).unwrap();
                let t =
                    code_tests(&inputs[..count], &mixing[..count], &masks[..count], owned).unwrap();
                (m, t, batch_counts())
            });
            assert_eq!(got_messages.as_slice(), &expected_messages[..count]);
            assert_eq!(got_tests.as_slice(), &expected_tests[..count]);
            assert_eq!(
                counts,
                if count > 1 && workers > 1 {
                    (2, 0)
                } else {
                    (0, 2)
                }
            );
            for (i, v) in got_tests.iter().enumerate() {
                assert_eq!(
                    v.as_ptr() as usize,
                    pointers[i],
                    "blinder allocation was copied"
                );
            }
            // The parent's aggregate claim is still formed serially in this
            // same root/column order. Equality here prevents root permutation.
            let claim = |messages: &[Vec<E>]| {
                forms[..count]
                    .iter()
                    .zip(messages)
                    .fold(E::zero(), |sum, (f, m)| {
                        sum + f
                            .column
                            .iter()
                            .zip(m)
                            .fold(E::zero(), |s, (a, b)| s + *a * b)
                    })
            };
            assert_eq!(claim(&got_messages), claim(&expected_messages[..count]));
        }
    }
}

#[test]
fn buffer_geometry_and_batch_shapes_reject_before_computation() {
    let msg = [B::one(), B::from(7u64)];
    let padding = [B::from(11u64)];
    for (r, c, p) in [
        (0, 2, 0),
        (1, 0, 0),
        (2, 2, 0),
        (1, 2, 0),
        (1, 2, 2),
        (usize::MAX, 2, 1),
    ] {
        assert!(Rows::new(&msg, &padding, r, c, p).is_err());
    }
    let input = Rows::new(&msg, &padding, 1, 2, 1).unwrap();
    let form = Functional {
        row: vec![E::one()],
        column: vec![E::one(); 3],
    };
    assert_eq!(combined_messages(&[input], &[]).err(), Some(Error::Shape));
    let bad_form = Functional {
        row: vec![],
        column: vec![E::one(); 3],
    };
    assert_eq!(
        combined_messages(&[input], &[bad_form]).err(),
        Some(Error::Shape)
    );
    assert!(combined_messages(&[input], &[form]).is_ok());
    let mask = vec![E::one(); 3];
    let blinder = vec![E::one(); 3];
    let weights = vec![E::one(); 2];
    assert_eq!(
        code_tests(&[input], &[], &[mask.clone()], vec![blinder.clone()]).err(),
        Some(Error::Shape)
    );
    assert_eq!(
        code_tests(&[input], &[vec![]], &[mask.clone()], vec![blinder.clone()]).err(),
        Some(Error::Shape)
    );
    assert_eq!(
        code_tests(&[input], &[weights.clone()], &[], vec![blinder.clone()]).err(),
        Some(Error::Shape)
    );
    assert_eq!(
        code_tests(
            &[input],
            &[weights.clone()],
            &[vec![]],
            vec![blinder.clone()]
        )
        .err(),
        Some(Error::Shape)
    );
    assert_eq!(
        code_tests(&[input], &[weights.clone()], &[mask.clone()], vec![]).err(),
        Some(Error::Shape)
    );
    assert_eq!(
        code_tests(&[input], &[weights.clone()], &[mask.clone()], vec![vec![]]).err(),
        Some(Error::Shape)
    );
    assert!(code_tests(&[input], &[weights], &[mask], vec![blinder]).is_ok());
}
