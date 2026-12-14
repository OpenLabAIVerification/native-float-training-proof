//! K5: ungated host model. It shares no code with the pin oracle
//! except `RsEncoder` for large encodes; the laptop test compares the two.
//!
//! Layout: the row-major `m_rows x n_enc` canonical-u64 codeword, leaves one
//! Keccak-256 per column, levels `levels[0]` = leaves .. last = `[root]`, and
//! the column-major codeword `col[j * m_rows + i]`.

use crate::gpu1to1::core::{B, Digest, E};
use ark_ff::{PrimeField, Zero};
use rayon::prelude::*;
use sha3::{Digest as _, Keccak256};

/// Canonical u64 of a base element.
pub fn canon(x: B) -> u64 {
    x.into_bigint().0[0]
}

/// The Montgomery limb `arkworks` stores for canonical `x` (R = 2^32 - 1).
pub fn mont_model(x: u64) -> u64 {
    B::from(x).0.0[0]
}

/// `[msg | pad | 0]` per row, canonical. `rows` = number of rows.
pub fn layout_model(msg: &[B], pad: &[B], rows: usize, m_cols: usize, pad_cols: usize, n_enc: usize) -> Vec<u64> {
    let mut out = vec![0u64; rows * n_enc];
    for r in 0..rows {
        for c in 0..m_cols {
            out[r * n_enc + c] = canon(msg[r * m_cols + c]);
        }
        for c in 0..pad_cols {
            out[r * n_enc + m_cols + c] = canon(pad[r * pad_cols + c]);
        }
    }
    out
}

/// The size-`n` evaluation domain generator the pin's encoders use.
fn omega(n: usize) -> B {
    use ark_poly::EvaluationDomain;
    match ark_poly::Radix2EvaluationDomain::<B>::new(n) {
        Some(d) => d.group_gen(),
        None => B::zero(),
    }
}

/// Naive DFT of one row of coefficients: `out[k] = sum_i c_i w^(ik)`.
pub fn dft_naive(coeffs: &[u64]) -> Vec<u64> {
    let n = coeffs.len();
    let w = omega(n);
    let mut out = vec![0u64; n];
    let mut wk = B::from(1u64);
    for o in out.iter_mut() {
        let mut acc = B::zero();
        let mut x = B::from(1u64);
        for &c in coeffs {
            acc += B::from(c) * x;
            x *= wk;
        }
        *o = canon(acc);
        wk *= w;
    }
    out
}

/// Model: encode every `n_enc` row of a layout. Naive DFT up to 2^10, else the
/// pin `RsEncoder` (its rows are `[msg | pad]` with `pad <= m`, as the layout).
pub fn encode_model(layout: &[u64], n_enc: usize) -> Vec<u64> {
    if n_enc <= 1 << 10 {
        return layout.par_chunks(n_enc).flat_map_iter(dft_naive).collect();
    }
    let m = n_enc / 2;
    let enc = crate::hash_pcs::RsEncoder::<B>::new(m);
    layout
        .par_chunks(n_enc)
        .flat_map_iter(|row| {
            let msg: Vec<B> = row[..m].iter().map(|&x| B::from(x)).collect();
            let pad: Vec<B> = row[m..].iter().map(|&x| B::from(x)).collect();
            let mut out = vec![B::zero(); n_enc];
            let mut scratch = vec![B::zero(); n_enc];
            enc.encode_into_padded(&msg, &pad, &mut out, &mut scratch);
            out.into_iter().map(canon)
        })
        .collect()
}

/// Keccak-256 of canonical u64 words, LE.
pub fn leaf_model(col: &[u64]) -> Digest {
    let mut h = Keccak256::new();
    for x in col {
        h.update(x.to_le_bytes());
    }
    h.finalize().into()
}

/// One leaf per column of a row-major `m_rows x n_enc` codeword.
pub fn leaves_model(enc: &[u64], m_rows: usize, n_enc: usize) -> Vec<Digest> {
    (0..n_enc)
        .into_par_iter()
        .map(|j| {
            let col: Vec<u64> = (0..m_rows).map(|i| enc[i * n_enc + j]).collect();
            leaf_model(&col)
        })
        .collect()
}

/// Model: the mask leaf `Keccak(c0 LE || c1 LE ...)`, every coordinate.
pub fn leaf_ext_model(e: E) -> Digest {
    leaf_model(&crate::goldilocks::ext_coords(&e).map(canon))
}

fn node_model(a: &Digest, b: &Digest) -> Digest {
    let mut h = Keccak256::new();
    h.update(a);
    h.update(b);
    h.finalize().into()
}

/// Model. `None` for a leaf count that is not a power of two.
pub fn levels_model(leaves: Vec<Digest>) -> Option<Vec<Vec<Digest>>> {
    if !leaves.len().is_power_of_two() {
        return None;
    }
    let mut lv = vec![leaves];
    loop {
        let cur = &lv[lv.len() - 1];
        if cur.len() <= 1 {
            break;
        }
        let next: Vec<Digest> = cur.par_chunks(2).map(|p| node_model(&p[0], &p[1])).collect();
        lv.push(next);
    }
    Some(lv)
}

/// Model, canonical: `col[j * m_rows + i] = enc[i * n_enc + j]`.
pub fn transpose_model(enc: &[u64], m_rows: usize, n_enc: usize) -> Vec<u64> {
    let mut out = vec![0u64; enc.len()];
    for i in 0..m_rows {
        for j in 0..n_enc {
            out[j * m_rows + i] = enc[i * n_enc + j];
        }
    }
    out
}

/// Model: the sibling of each level but the root.
pub fn paths_model(levels: &[Vec<Digest>], idx: usize) -> Vec<Digest> {
    let mut out = Vec::new();
    let mut k = idx;
    for lvl in levels.iter().take(levels.len().saturating_sub(1)) {
        out.push(lvl[k ^ 1]);
        k >>= 1;
    }
    out
}

/// Model: `v[j] = sum_i eq_row[i] * msg[i * m_cols + j]`, a serial loop.
pub fn rowcombine_model(msg: &[B], eq_row: &[E], m_rows: usize, m_cols: usize) -> Vec<E> {
    let mut v = vec![E::zero(); m_cols];
    for i in 0..m_rows {
        for j in 0..m_cols {
            let m = crate::goldilocks::lift(msg[i * m_cols + j]);
            v[j] += eq_row[i] * m;
        }
    }
    v
}

/// Model: `sum_j eq_col[j] * v[j]`.
pub fn value_model(eq_col: &[E], v: &[E]) -> E {
    let mut s = E::zero();
    for (a, b) in eq_col.iter().zip(v) {
        s += *a * *b;
    }
    s
}

/// The parts of one commit, on the host: levels and the column-major codeword in
/// field form. This is also the host fallback of the K5 commit hooks.
pub struct CommitPartsModel {
    pub levels: Vec<Vec<Digest>>,
    pub encoded_col: Vec<B>,
}

/// The commit without the register step, from the host inputs (no draw). `None`
/// for a shape the pin refuses (a leaf count that is not a power of two).
pub fn commit_parts_model(
    msg: &[B],
    pad: &[B],
    pad_cols: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
) -> Option<CommitPartsModel> {
    if !n_enc.is_power_of_two() || n_enc < 2 * m_cols || pad_cols > n_enc - m_cols {
        return None;
    }
    let lay = layout_model(msg, pad, m_rows, m_cols, pad_cols, n_enc);
    let enc = encode_fast(&lay, n_enc);
    let levels = levels_model(leaves_model(&enc, m_rows, n_enc))?;
    let encoded_col = (0..n_enc * m_rows)
        .into_par_iter()
        .map(|k| {
            let (j, i) = (k / m_rows, k % m_rows);
            B::from(enc[i * n_enc + j])
        })
        .collect();
    Some(CommitPartsModel { levels, encoded_col })
}

/// The fallback encode: `RsEncoder` at every size (the naive DFT is for tests).
fn encode_fast(layout: &[u64], n_enc: usize) -> Vec<u64> {
    if n_enc < 2 {
        return layout.to_vec();
    }
    let m = n_enc / 2;
    let enc = crate::hash_pcs::RsEncoder::<B>::new(m);
    let mut out = vec![0u64; layout.len()];
    out.par_chunks_mut(n_enc).zip(layout.par_chunks(n_enc)).for_each(|(o, row)| {
        let msg: Vec<B> = row[..m].iter().map(|&x| B::from(x)).collect();
        let pad: Vec<B> = row[m..].iter().map(|&x| B::from(x)).collect();
        let mut w = vec![B::zero(); n_enc];
        let mut scratch = vec![B::zero(); n_enc];
        enc.encode_into_padded(&msg, &pad, &mut w, &mut scratch);
        for (d, s) in o.iter_mut().zip(w) {
            *d = canon(s);
        }
    });
    out
}

/// `B` from a Montgomery limb, with no multiply (the device Montgomery mode).
pub fn from_mont(x: u64) -> B {
    B::new_unchecked(ark_ff::BigInt([x]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    const P: u64 = 0xFFFF_FFFF_0000_0001;

    fn vals(rng: &mut impl ark_std::rand::RngCore, n: usize) -> Vec<B> {
        let edge = [0u64, 1, P - 1, 1 << 32, 1 << 63];
        (0..n).map(|k| if k < edge.len() { B::from(edge[k]) } else { B::rand(rng) }).collect()
    }

    #[test]
    fn k5_model_leaf_equals_hash_col() {
        let mut rng = test_rng();
        for m_rows in [1usize, 2, 16, 17, 18, 34, 35, 512] {
            let col = vals(&mut rng, m_rows);
            let u: Vec<u64> = col.iter().map(|&x| canon(x)).collect();
            assert_eq!(leaf_model(&u), zkml_reduction::hash_pcs::hash_col(&col), "m_rows {m_rows}");
        }
        let e = crate::test_ext::ext_draw(|| B::rand(&mut rng));
        assert_eq!(leaf_ext_model(e), zkml_reduction::hash_pcs::hash_mask_leaf(&e));
    }

    #[test]
    fn k5_model_levels_equal_build_tree() {
        for n in [1usize, 2, 4, 1024] {
            let leaves: Vec<Digest> = (0..n).map(|k| leaf_model(&[k as u64])).collect();
            let m = levels_model(leaves.clone());
            assert_eq!(m.as_ref(), Some(&crate::hash_pcs::build_tree(leaves.clone())), "n {n}");
            let lv = m.unwrap_or_default();
            for idx in [0usize, 1, n - 1, n / 3] {
                if n == 1 && idx > 0 {
                    continue;
                }
                assert_eq!(paths_model(&lv, idx), crate::hash_pcs::merkle_path(&lv, idx), "n {n} idx {idx}");
            }
        }
        assert!(levels_model(vec![[0u8; 32]; 3]).is_none());
    }

    #[test]
    fn k5_model_encode_equals_rs_encoder() {
        let mut rng = test_rng();
        for (m_cols, pad_cols) in [(1usize, 0usize), (1, 1), (4, 0), (4, 2), (64, 32), (512, 1), (1024, 0)] {
            let n_enc = 2 * m_cols;
            let rows = 3;
            let msg = vals(&mut rng, rows * m_cols);
            let pad = vals(&mut rng, rows * pad_cols);
            let lay = layout_model(&msg, &pad, rows, m_cols, pad_cols, n_enc);
            let fast = encode_fast(&lay, n_enc);
            if n_enc <= 1 << 10 {
                assert_eq!(encode_model(&lay, n_enc), fast, "naive vs RsEncoder m_cols {m_cols}");
            }
            for r in 0..rows {
                let coeffs: Vec<B> = lay[r * n_enc..(r + 1) * n_enc].iter().map(|&x| B::from(x)).collect();
                let refc = zkml_reduction::hash_pcs::rs_encode_to(&coeffs, n_enc);
                let got: Vec<u64> = refc.iter().map(|&x| canon(x)).collect();
                assert_eq!(&fast[r * n_enc..(r + 1) * n_enc], &got[..], "row {r}");
            }
        }
    }

    #[test]
    fn k5_model_transpose_equals_colmajor_par() {
        let mut rng = test_rng();
        for (m_rows, n_enc) in [(1usize, 2usize), (2, 8), (3, 64), (17, 128), (5, 4)] {
            let enc: Vec<u64> = (0..m_rows * n_enc).map(|_| canon(B::rand(&mut rng))).collect();
            let t = transpose_model(&enc, m_rows, n_enc);
            let pin: Vec<B> = crate::hash_pcs::colmajor_par(m_rows, n_enc, |i, j| B::from(enc[i * n_enc + j]));
            let mine: Vec<B> = t.iter().map(|&x| from_mont(mont_model(x))).collect();
            assert_eq!(mine, pin, "{m_rows}x{n_enc}");
        }
        for x in [0u64, 1, P - 1, 1 << 32, 1 << 63, 12345] {
            assert_eq!(from_mont(mont_model(x)), B::from(x), "x {x}");
        }
    }

    #[test]
    fn k5_model_rowcombine_equals_mle_fold() {
        let mut rng = test_rng();
        for (m_rows, m_cols) in [(1usize, 1usize), (2, 2), (3, 64), (16, 4), (17, 2)] {
            let msg = vals(&mut rng, m_rows * m_cols);
            let eq: Vec<E> = (0..m_rows).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
            let v = rowcombine_model(&msg, &eq, m_rows, m_cols);
            for j in 0..m_cols {
                let mut s = E::zero();
                for i in 0..m_rows {
                    s += eq[i] * zkml_reduction::hash_pcs::lift2(msg[i * m_cols + j]);
                }
                assert_eq!(v[j], s);
            }
            let eqc: Vec<E> = (0..m_cols).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
            let fold = eqc.iter().zip(&v).fold(E::zero(), |s, (a, b)| s + *a * *b);
            assert_eq!(value_model(&eqc, &v), fold);
        }
    }

    #[test]
    fn k5_model_commit_parts_open_ready() {
        let mut rng = test_rng();
        for (m_rows, m_cols, pad_cols) in [(2usize, 4usize, 0usize), (8, 16, 3), (1, 2, 1)] {
            let n_enc = 2 * m_cols;
            let msg = vals(&mut rng, m_rows * m_cols);
            let pad = vals(&mut rng, m_rows * pad_cols);
            let parts = commit_parts_model(&msg, &pad, pad_cols, m_rows, m_cols, n_enc);
            let parts = parts.unwrap_or(CommitPartsModel { levels: vec![], encoded_col: vec![] });
            let lay = layout_model(&msg, &pad, m_rows, m_cols, pad_cols, n_enc);
            let enc = encode_model(&lay, n_enc);
            let leaves: Vec<Digest> = (0..n_enc)
                .map(|j| {
                    let col: Vec<B> = (0..m_rows).map(|i| B::from(enc[i * n_enc + j])).collect();
                    zkml_reduction::hash_pcs::hash_col(&col)
                })
                .collect();
            assert_eq!(parts.levels, crate::hash_pcs::build_tree(leaves));
            let pin: Vec<B> = crate::hash_pcs::colmajor_par(m_rows, n_enc, |i, j| B::from(enc[i * n_enc + j]));
            assert_eq!(parts.encoded_col, pin);
        }
        assert!(commit_parts_model(&[], &[], 0, 1, 3, 6).is_none());
    }
}
