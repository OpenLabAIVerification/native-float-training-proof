#![cfg(test)]
//! The gates on [`causal_blocks`] / [`block_point`] — the two public
//! functions that decide WHICH score positions the wide-exp reveal is paid
//! for. Both are pure functions of `n_s_vars`; nothing here reads a proof.
use super::*;
use crate::sumcheck_ext::eval_base_at_ext;
use ark_std::{rand::SeedableRng, UniformRand};

/// THE CORRECTNESS ANCHOR of the whole lever.
///
/// Three properties, and the third is the one that makes the skip safe:
///
/// 1. the block ROW ranges partition `[0, s)` — one `s_max` per row, no
///    cross-block softmax rescaling, and `Σ s_max.len() == s` per head;
/// 2. every UNMASKED position `(i, j ≤ i)` is inside some block;
/// 3. therefore every skipped position is STRICTLY ABOVE THE DIAGONAL,
///    where the public mask makes `exp` identically zero.
///
/// It also pins the cover AREA against the closed form, so a change to
/// [`CAUSAL_BLOCK_DEPTH`] that silently stopped covering something (or
/// stopped saving anything) is a red test rather than a quiet regression.
#[test]
fn the_cover_is_row_disjoint_and_never_crosses_the_diagonal() {
    for n in 1..=10usize {
        let s = 1usize << n;
        let blocks = causal_blocks(n, 6);
        let mut covered = vec![false; s * s];
        let mut rows_seen = vec![0usize; s];
        let mut area = 0usize;
        for &(nrv, ncv, row_lo) in &blocks {
            let (rows, cols) = (1usize << nrv, 1usize << ncv);
            assert!(row_lo % rows == 0, "n={n}: block row offset is not aligned");
            assert!(row_lo + rows <= s && cols <= s, "n={n}: block escapes the matrix");
            area += rows * cols;
            for r in 0..rows {
                rows_seen[row_lo + r] += 1;
                for c in 0..cols {
                    covered[(row_lo + r) * s + c] = true;
                }
            }
        }
        // (1) the row ranges PARTITION the query axis.
        assert!(rows_seen.iter().all(|&k| k == 1), "n={n}: rows are not partitioned");
        // (2) + (3): covered ⊇ lower triangle, skipped ⊆ strict upper.
        let mut skipped = 0usize;
        for i in 0..s {
            for j in 0..s {
                if covered[i * s + j] {
                    continue;
                }
                skipped += 1;
                assert!(
                    j > i,
                    "n={n}: SKIPPED AN UNMASKED POSITION (i={i}, j={j}) — the cover has \
                     dropped a score the model actually attends to"
                );
            }
        }
        assert_eq!(area + skipped, s * s, "n={n}: cover accounting");
        // The closed form for the area: `4^-d + Σ_{k=1..d} 2^(2k-2d-1)`.
        let d = CAUSAL_BLOCK_DEPTH.min(n - 1);
        let base = n - d;
        let want = (1usize << (2 * base))
            + (1..=d).map(|k| 1usize << (2 * (base + k) - 1)).sum::<usize>();
        assert_eq!(area, want, "n={n}: cover area moved");
        // And the saving is real at every arity the production shape uses.
        if n >= 4 {
            assert!(area * 4 < s * s * 3, "n={n}: the cover saves less than 25%");
        }
        let strict_upper = s * s.saturating_sub(1) / 2;
        assert!(skipped <= strict_upper, "n={n}: skipped more than the strict upper triangle");
    }
}

/// FAIL-WITHOUT-THE-FIX twin of the above: a cover that keeps the same block
/// COUNT and the same total area but shifts one block's columns down by a
/// factor of two — i.e. the shape you get from an off-by-one in the
/// `nrv + 1` column width — drops real, unmasked scores. Asserting that the
/// gate above REJECTS it is what proves the gate is load-bearing.
#[test]
fn a_cover_one_column_level_too_narrow_is_caught() {
    let n = 8usize;
    let s = 1usize << n;
    let mut blocks = causal_blocks(n, 6);
    let last = blocks.len() - 1;
    blocks[last].1 -= 1; // the "cols = rows" off-by-one
    let mut covered = vec![false; s * s];
    for &(nrv, ncv, row_lo) in &blocks {
        for r in 0..1usize << nrv {
            for c in 0..1usize << ncv {
                covered[(row_lo + r) * s + c] = true;
            }
        }
    }
    assert!(
        (0..s).any(|i| (0..=i).any(|j| !covered[i * s + j])),
        "the narrowed cover was supposed to drop an unmasked score and did not — the \
         row-disjointness gate would then be pinning nothing"
    );
}

/// [`block_point`] must be the IDENTITY on claims: the MLE of a block's own
/// sub-matrix at `rho` is the MLE of the whole matrix at the lifted point.
/// This is what lets each block's scaled claim go straight into the FULL-arity
/// Q·Kᵀ reduction with no extra argument.
#[test]
fn a_block_claim_is_a_full_matrix_claim_at_the_lifted_point() {
    let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(20260825);
    for n in 1..=5usize {
        let s = 1usize << n;
        // A dense matrix that is ZERO outside the cover — which is exactly
        // the shape the reveal reconstructs.
        let blocks = causal_blocks(n, 6);
        let full: Vec<B> = (0..s * s).map(|_| B::rand(&mut rng)).collect();
        for &blk in &blocks {
            let (nrv, ncv, row_lo) = blk;
            let (rows, cols) = (1usize << nrv, 1usize << ncv);
            let sub: Vec<B> = (0..rows)
                .flat_map(|r| full[(row_lo + r) * s..(row_lo + r) * s + cols].to_vec())
                .collect();
            let rho: Vec<E> = (0..nrv + ncv).map(|_| E::rand(&mut rng)).collect();
            let lifted = block_point(n, blk, &rho);
            assert_eq!(lifted.len(), 2 * n, "n={n}: lifted arity");
            assert_eq!(
                eval_base_at_ext(&sub, &rho),
                eval_base_at_ext(&full, &lifted),
                "n={n}: block ({nrv},{ncv},{row_lo}) claim is not the full-matrix claim"
            );
        }
    }
}

/// **THE DECOMPOSITION THE COMMITTED ARM REPLACES `e_pub` WITH.**
///
/// The reveal path meets the whole-matrix exp claim by rebuilding the `s × s`
/// matrix and evaluating it densely. With the matrix COMMITTED there is
/// nothing to rebuild, so the claim is met by the blocks' own openings under
/// [`block_subpoint`]'s public weights:
///
/// ```text
///   E_full(pt) = Σ_b  w_b · E_b(sub_b)
/// ```
///
/// This holds only because the cover is DISJOINT and everything outside it is
/// zero, so the second arm below asserts the converse: put one nonzero
/// element outside the cover and the identity must FAIL. Without that, a
/// weight bug and a cover bug would both pass the first arm.
#[test]
fn the_full_exp_claim_is_the_weighted_sum_of_the_block_claims() {
    let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(20260903);
    for n in 1..=5usize {
        let s = 1usize << n;
        let blocks = causal_blocks(n, 6);
        // Zero outside the cover — the shape the committed arm actually has.
        let mut full = vec![B::from(0u64); s * s];
        for &(nrv, ncv, row_lo) in &blocks {
            for r in 0..1usize << nrv {
                for c in 0..1usize << ncv {
                    full[(row_lo + r) * s + c] = B::rand(&mut rng);
                }
            }
        }
        let pt: Vec<E> = (0..2 * n).map(|_| E::rand(&mut rng)).collect();
        let want = eval_base_at_ext(&full, &pt);
        let got = |m: &[B]| -> E {
            blocks
                .iter()
                .map(|&blk| {
                    let (nrv, ncv, row_lo) = blk;
                    let (rows, cols) = (1usize << nrv, 1usize << ncv);
                    let sub: Vec<B> = (0..rows)
                        .flat_map(|r| m[(row_lo + r) * s..(row_lo + r) * s + cols].to_vec())
                        .collect();
                    let (sub_pt, w) = block_subpoint(n, blk, &pt);
                    assert_eq!(sub_pt.len(), nrv + ncv, "n={n}: sub-point arity");
                    w * eval_base_at_ext(&sub, &sub_pt)
                })
                .sum::<E>()
        };
        assert_eq!(want, got(&full), "n={n}: the block decomposition is not the full claim");

        // The converse: an element the cover does NOT reach is invisible to
        // the decomposition, which is precisely why skipping it has to be a
        // public-zero entitlement and not a convention.
        if let Some(i) = (0..s * s).find(|&i| {
            !blocks.iter().any(|&(nrv, ncv, row_lo)| {
                let (r, c) = (i / s, i % s);
                r >= row_lo && r < row_lo + (1 << nrv) && c < (1 << ncv)
            })
        }) {
            let mut tampered = full.clone();
            tampered[i] = B::from(7u64);
            assert_ne!(
                eval_base_at_ext(&tampered, &pt),
                got(&tampered),
                "n={n}: a nonzero OUTSIDE the cover left the decomposition unchanged, so the \
                 identity is not testing the cover at all"
            );
        }
    }
}
