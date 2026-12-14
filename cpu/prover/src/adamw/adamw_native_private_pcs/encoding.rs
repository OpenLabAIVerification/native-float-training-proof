//! Prover-only owned scratch for the unchanged reference RS transform.
//!
//! The reduction/verifier's `rs_encode_ext_to` remains the oracle. This helper
//! avoids constructing short coordinate vectors and then copying each twice.
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use ark_ff::Zero;
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};

pub(super) fn rs_encode_ext_to_owned(values: &[E], encoded: usize) -> Vec<E> {
    assert!(
        values.len() <= encoded,
        "message ({}) longer than the codeword ({encoded})",
        values.len()
    );
    // The exact same base-field domain/transform as rs_encode_to. Native roots
    // supply a power of two; retaining the library's domain behavior also
    // preserves the reference's behavior for smaller standalone test inputs.
    let domain = Radix2EvaluationDomain::<B>::new(encoded).unwrap();
    let mut c0 = vec![B::zero(); encoded];
    let mut c1 = vec![B::zero(); encoded];
    for ((a, b), value) in c0.iter_mut().zip(&mut c1).zip(values) {
        *a = value.c0;
        *b = value.c1;
    }
    rayon::join(
        || domain.fft_in_place(&mut c0),
        || domain.fft_in_place(&mut c1),
    );
    c0.into_iter().zip(c1).map(|(a, b)| E::new(a, b)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{One, PrimeField};
    use zkml_reduction::adamw_native_private_pcs::{self as native, Root};
    use zkml_reduction::hash_pcs::{horner_ext, rs_encode_ext_to};

    fn public_values(length: usize, pattern: usize) -> Vec<E> {
        (0..length)
            .map(|i| match pattern {
                0 => E::zero(),
                1 => E::new(
                    B::from((i as u64).wrapping_mul(17).wrapping_add(3)),
                    B::zero(),
                ),
                _ => {
                    let a = match i % 5 {
                        0 => B::zero(),
                        1 => B::one(),
                        2 => -B::one(),
                        3 => B::from(u64::MAX),
                        _ => B::from((i as u64).wrapping_mul(1_000_003).wrapping_add(97)),
                    };
                    let b = match i % 3 {
                        0 => -B::one(),
                        1 => B::zero(),
                        _ => B::from((i as u64).wrapping_mul(65_537).wrapping_add(11)),
                    };
                    E::new(a, b)
                }
            })
            .collect()
    }
    fn bytes(values: &[E]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| {
                let mut out = [0u8; 16];
                out[..8].copy_from_slice(&v.c0.into_bigint().as_ref()[0].to_le_bytes());
                out[8..].copy_from_slice(&v.c1.into_bigint().as_ref()[0].to_le_bytes());
                out
            })
            .collect()
    }
    fn native_shapes() -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for variables in native::MIN_VARIABLES..=native::MAX_VARIABLES {
            let root = Root {
                variables,
                commitment: crate::hash_pcs::LigeroCommitment::with_hiding(
                    [variables as u8; 32],
                    true,
                ),
            };
            let (_, columns, encoded, pad) = native::geometry(&root).unwrap();
            out.push((columns + pad, encoded));
        }
        out.sort_unstable();
        out.dedup();
        out
    }
    #[test]
    fn owned_fft_matches_reference_at_all_native_geometry_shapes_and_workers() {
        for (length, encoded) in native_shapes() {
            for pattern in 0..3 {
                let values = public_values(length, pattern);
                let expected = rs_encode_ext_to(&values, encoded);
                let expected_bytes = bytes(&expected);
                for workers in [1, 2, 4] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(workers)
                        .build()
                        .unwrap();
                    let actual = pool.install(|| rs_encode_ext_to_owned(&values, encoded));
                    assert_eq!(
                        actual, expected,
                        "native length={length} encoded={encoded} workers={workers} pattern={pattern}"
                    );
                    assert_eq!(bytes(&actual), expected_bytes);
                }
            }
        }
    }
    #[test]
    fn owned_fft_short_full_and_non_power_of_two_inputs_match_reference() {
        for encoded in [0, 1, 2, 3, 8, 32, 32768, 65536, 131072] {
            let mut lengths = vec![0, 1.min(encoded), encoded / 2, encoded];
            lengths.sort_unstable();
            lengths.dedup();
            for length in lengths {
                let values = public_values(length, 2);
                let expected = rs_encode_ext_to(&values, encoded);
                assert_eq!(
                    bytes(&rs_encode_ext_to_owned(&values, encoded)),
                    bytes(&expected),
                    "length={length} encoded={encoded}"
                );
            }
        }
    }
    #[test]
    fn owned_fft_matches_independent_horner_at_domain_points() {
        let mut shapes = vec![(0, 1), (1, 1), (3, 8), (32, 32)];
        shapes.extend(native_shapes());
        for (length, encoded) in shapes {
            let values = public_values(length, 2);
            let actual = rs_encode_ext_to_owned(&values, encoded);
            let domain = Radix2EvaluationDomain::<B>::new(encoded).unwrap();
            let points: Vec<_> = if encoded <= 32 {
                (0..domain.size()).collect()
            } else {
                vec![0, 1, 17, domain.size() / 2, domain.size() - 1]
            };
            for j in points {
                assert_eq!(
                    actual[j],
                    horner_ext(&values, domain.element(j)),
                    "length={length} encoded={encoded} point={j}"
                );
            }
        }
    }
    #[test]
    fn owned_fft_preserves_reference_overlong_and_unsupported_domain_refusal() {
        let mut cases = vec![(3, 2), (9, 8)];
        if let Some(encoded) = 1usize.checked_shl(40) {
            cases.push((1, encoded));
        }
        for (length, encoded) in cases {
            let values = public_values(length, 2);
            assert!(std::panic::catch_unwind(|| rs_encode_ext_to(&values, encoded)).is_err());
            assert!(std::panic::catch_unwind(|| rs_encode_ext_to_owned(&values, encoded)).is_err());
        }
    }
}
