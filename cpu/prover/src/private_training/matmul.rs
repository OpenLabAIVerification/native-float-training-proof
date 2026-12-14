//! Native private exact-field matrix multiplication, retaining original roots.
//! No IEEE floating-point rounding, FP8 conversion, or full-training claim is
//! implied. FreshCommitment preserves native lifetime opening counters.
use super::masked_inner_product as ip;
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_weights, lift};
use ark_ff::Zero;
use zkml_reduction::private_training::matmul::{
    self as shared, Error, Matrix, Proof, Shape, Statement,
};
/// Slices contain the ORIGINAL physical row-major tensor. A public transpose
/// view changes logical indexing without copying or recommitting that tensor.
pub struct Inputs<'a> {
    pub a: &'a [B],
    pub b: &'a [B],
    pub c: &'a [B],
}
pub struct Roots {
    pub a: FreshCommitment,
    pub b: FreshCommitment,
    pub c: FreshCommitment,
}
pub fn commit(input: &Inputs<'_>) -> Result<Roots, Error> {
    Ok(Roots {
        a: FreshCommitment::commit(input.a).map_err(|_| Error::Commitment)?,
        b: FreshCommitment::commit(input.b).map_err(|_| Error::Commitment)?,
        c: FreshCommitment::commit(input.c).map_err(|_| Error::Commitment)?,
    })
}
impl Roots {
    pub fn statement(&self, shape: Shape, transpose: [bool; 3], context: &[u8]) -> Statement {
        Statement {
            shape,
            a: Matrix {
                root: self.a.public_root(),
                transpose: transpose[0],
            },
            b: Matrix {
                root: self.b.public_root(),
                transpose: transpose[1],
            },
            c: Matrix {
                root: self.c.public_root(),
                transpose: transpose[2],
            },
            context: context.to_vec(),
        }
    }
}
fn index(row: usize, column: usize, rows: usize, columns: usize, transpose: bool) -> usize {
    if transpose {
        column * rows + row
    } else {
        row * columns + column
    }
}
struct Folded {
    a: Vec<E>,
    b: Vec<E>,
    c: E,
}
fn folded_inputs(st: &Statement, input: &Inputs<'_>) -> Result<Folded, Error> {
    let (m, k, n) = st.shape.dimensions()?;
    if input.a.len() != m * k || input.b.len() != k * n || input.c.len() != m * n {
        return Err(Error::Shape);
    }
    let p = shared::points(st)?;
    let row = eq_weights(&p.row);
    let column = eq_weights(&p.column);
    let a = (0..k)
        .map(|inner| {
            (0..m)
                .map(|i| row[i] * lift(input.a[index(i, inner, m, k, st.a.transpose)]))
                .sum()
        })
        .collect();
    let b = (0..k)
        .map(|inner| {
            (0..n)
                .map(|j| column[j] * lift(input.b[index(inner, j, k, n, st.b.transpose)]))
                .sum()
        })
        .collect();
    let mut c = E::zero();
    for i in 0..m {
        for j in 0..n {
            c += row[i] * column[j] * lift(input.c[index(i, j, m, n, st.c.transpose)]);
        }
    }
    Ok(Folded { a, b, c })
}
/// Prove using caller-owned native allocations; no root, transpose tensor or
/// endpoint commitment is recreated. The tables only construct the witness:
/// terminal PCS openings authenticate them against st.a, st.b and st.c.
///
/// This spends ONE opening for each of A/B/C. If operands alias, each occurrence
/// is charged to the SAME allocation, and the backend's cap of five is retained.
pub fn prove(
    st: &Statement,
    input: &Inputs<'_>,
    a_state: &FreshCommitment,
    b_state: &FreshCommitment,
    c_state: &FreshCommitment,
) -> Result<Proof, Error> {
    st.validate()?;
    if !zkml_reduction::private_training::masked_inner_product::same_root(
        &st.a.root,
        &a_state.public_root(),
    ) || !zkml_reduction::private_training::masked_inner_product::same_root(
        &st.b.root,
        &b_state.public_root(),
    ) || !zkml_reduction::private_training::masked_inner_product::same_root(
        &st.c.root,
        &c_state.public_root(),
    ) {
        return Err(Error::Commitment);
    }
    let folded = folded_inputs(st, input)?;
    let (proof, _) = ip::prove(
        &shared::inner_statement(st)?,
        &folded.a,
        &folded.b,
        folded.c,
        a_state,
        b_state,
        c_state,
    )
    .map_err(Error::InnerProduct)?;
    Ok(proof)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::One;
    use zkml_reduction::adamw_native_private_pcs as pcs;
    use zkml_reduction::hash_pcs::LigeroCommitment;
    fn root(tag: u8) -> pcs::Root {
        // Dummy values support algebra/transcript tests ONLY; no proof claim.
        pcs::Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment {
                root: [tag; 32],
                hide: true,
            },
        }
    }
    fn transpose(values: &[B], rows: usize, columns: usize) -> Vec<B> {
        (0..columns)
            .flat_map(|j| (0..rows).map(move |i| values[i * columns + j]))
            .collect()
    }
    #[test]
    fn private_matmul_fold_matches_true_product_all_transpose_views() {
        let shape = Shape {
            log_m: 1,
            log_k: 2,
            log_n: 1,
        };
        let (m, k, n) = shape.dimensions().unwrap();
        let a: Vec<_> = (0..m * k).map(|i| B::from((i + 1) as u64)).collect();
        let b: Vec<_> = (0..k * n).map(|i| B::from((3 * i + 2) as u64)).collect();
        let mut c = vec![B::zero(); m * n];
        for i in 0..m {
            for j in 0..n {
                for q in 0..k {
                    c[i * n + j] += a[i * k + q] * b[q * n + j];
                }
            }
        }
        for bits in 0..8 {
            let flags = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            let a_storage = if flags[0] {
                transpose(&a, m, k)
            } else {
                a.clone()
            };
            let b_storage = if flags[1] {
                transpose(&b, k, n)
            } else {
                b.clone()
            };
            let c_storage = if flags[2] {
                transpose(&c, m, n)
            } else {
                c.clone()
            };
            let st = Statement {
                shape,
                a: Matrix {
                    root: root(1),
                    transpose: flags[0],
                },
                b: Matrix {
                    root: root(2),
                    transpose: flags[1],
                },
                c: Matrix {
                    root: root(3),
                    transpose: flags[2],
                },
                context: vec![bits],
            };
            let input = Inputs {
                a: &a_storage,
                b: &b_storage,
                c: &c_storage,
            };
            let folded = folded_inputs(&st, &input).unwrap();
            assert_eq!(
                folded
                    .a
                    .iter()
                    .zip(&folded.b)
                    .map(|(a, b)| *a * b)
                    .sum::<E>(),
                folded.c
            );
            let inner = shared::inner_statement(&st).unwrap();
            let point = [E::from(17u64), E::from(23u64)];
            let mut a_pad = a_storage;
            a_pad.resize(1 << pcs::MIN_VARIABLES, B::zero());
            let mut b_pad = b_storage;
            b_pad.resize(1 << pcs::MIN_VARIABLES, B::zero());
            assert_eq!(
                crate::sumcheck_ext::eval_ext_mle(&folded.a, &point),
                crate::sumcheck_ext::eval_base_at_ext(&a_pad, &inner.a.point(&point).unwrap())
            );
            assert_eq!(
                crate::sumcheck_ext::eval_ext_mle(&folded.b, &point),
                crate::sumcheck_ext::eval_base_at_ext(&b_pad, &inner.b.point(&point).unwrap())
            );
        }
    }
    #[test]
    fn private_matmul_altered_output_breaks_folded_relation() {
        let st = Statement {
            shape: Shape {
                log_m: 0,
                log_k: 1,
                log_n: 0,
            },
            a: Matrix {
                root: root(1),
                transpose: false,
            },
            b: Matrix {
                root: root(2),
                transpose: false,
            },
            c: Matrix {
                root: root(3),
                transpose: false,
            },
            context: vec![],
        };
        let a = [B::from(2u64), B::from(3u64)];
        let b = [B::from(5u64), B::from(7u64)];
        let good = [B::from(31u64)];
        let bad = [B::from(32u64)];
        let value = |c: &[B]| {
            let f = folded_inputs(&st, &Inputs { a: &a, b: &b, c }).unwrap();
            f.a.iter().zip(&f.b).map(|(a, b)| *a * b).sum::<E>() - f.c
        };
        assert!(value(&good).is_zero());
        assert_eq!(value(&bad), -E::one());
        assert!(
            folded_inputs(
                &st,
                &Inputs {
                    a: &a[..1],
                    b: &b,
                    c: &good
                }
            )
            .is_err()
        );
    }
    #[test]
    #[ignore = "real native PCS proof; run serially, separately from quick unit tests"]
    fn private_matmul_saved_proof_rejects_changed_statement_and_claims() {
        let a = [B::from(2u64), B::from(3u64), B::from(5u64), B::from(7u64)];
        // Logical B=[[11,13],[17,19]], held in its original transposed layout.
        let b = [
            B::from(11u64),
            B::from(17u64),
            B::from(13u64),
            B::from(19u64),
        ];
        let c = [
            B::from(73u64),
            B::from(83u64),
            B::from(174u64),
            B::from(198u64),
        ];
        let input = Inputs {
            a: &a,
            b: &b,
            c: &c,
        };
        let roots = commit(&input).unwrap();
        let st = roots.statement(
            Shape {
                log_m: 1,
                log_k: 1,
                log_n: 1,
            },
            [false, true, false],
            b"real-native-matmul-fixture",
        );
        let proof = prove(&st, &input, &roots.a, &roots.b, &roots.c).unwrap();
        shared::verify(&st, &proof).unwrap();
        assert_eq!(
            [
                roots.a.openings_used(),
                roots.b.openings_used(),
                roots.c.openings_used()
            ],
            [1, 1, 1]
        );
        let st_bytes = shared::statement_to_bytes(&st);
        let proof_bytes = shared::proof_to_bytes(&proof);
        let decoded_st = shared::statement_from_bytes(&st_bytes).unwrap();
        let decoded_proof = shared::proof_from_bytes(&proof_bytes).unwrap();
        shared::verify(&decoded_st, &decoded_proof).unwrap();
        for i in 0..3 {
            let mut wrong = st.clone();
            let matrix = match i {
                0 => &mut wrong.a,
                1 => &mut wrong.b,
                _ => &mut wrong.c,
            };
            matrix.root.commitment.root[0] ^= 1;
            assert!(shared::verify(&wrong, &proof).is_err());
        }
        let mut wrong = st.clone();
        wrong.b.transpose = false;
        assert!(shared::verify(&wrong, &proof).is_err());
        let mut wrong = st.clone();
        wrong.context.push(0);
        assert!(shared::verify(&wrong, &proof).is_err());
        let mut wrong = proof.clone();
        wrong.masked[2] += E::one();
        assert!(shared::verify(&st, &wrong).is_err());
        let mut wrong = proof.clone();
        wrong.mask_at += E::one();
        assert!(shared::verify(&st, &wrong).is_err());
        let mut trailing = proof_bytes;
        trailing.push(0);
        assert!(shared::proof_from_bytes(&trailing).is_err());
    }
}
