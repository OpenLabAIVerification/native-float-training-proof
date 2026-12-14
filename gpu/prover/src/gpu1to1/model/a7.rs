//! A7: ungated host model. It shares no code with the pin oracle;
//! the laptop test compares the two.
//!
//! H15: the causal mask as a dense MLE, `-2^26 * sum_{i < j} eq(y, j) eq(x, i)`
//! over the boolean cube (y = point[..ns], x = point[ns..], bit ns-1 the top).

use crate::gpu1to1::core::{B, E};
use crate::goldilocks::{ext_coords, ext_from_coords};

/// Largest `ns` the dense model takes (2^(2 ns) terms).
pub const DENSE_NS_MAX: usize = 7;

fn eq_table(z: &[E]) -> Vec<E> {
    let n = z.len();
    let one = E::from(1u64);
    (0..1usize << n)
        .map(|j| {
            (0..n).fold(one, |acc, k| if (j >> k) & 1 == 1 { acc * z[k] } else { acc * (one - z[k]) })
        })
        .collect()
}

/// The dense causal-mask MLE; `None` past `DENSE_NS_MAX` or on a bad arity.
pub fn causal_dense(ns: usize, point: &[E]) -> Option<E> {
    if ns > DENSE_NS_MAX || point.len() != 2 * ns {
        return None;
    }
    let (ey, ex) = (eq_table(&point[..ns]), eq_table(&point[ns..]));
    let mut acc = E::from(0u64);
    for (j, wy) in ey.iter().enumerate() {
        for wx in &ex[..j] {
            acc += *wy * *wx;
        }
    }
    Some(E::from(0u64) - acc * crate::goldilocks::lift(B::from(1u64 << 26)))
}

/// Test points: every coordinate from {0, 1, p-1} on the cube, else uniform.
pub fn causal_points(ns: usize, seed: u64) -> Vec<Vec<E>> {
    let p1 = B::from(super::k2::P - 1);
    let mut m = super::k2::Mix(seed);
    let mut out = vec![
        vec![E::from(0u64); 2 * ns],
        vec![E::from(1u64); 2 * ns],
        vec![crate::goldilocks::lift(p1); 2 * ns],
        vec![ext_from_coords(std::array::from_fn(|_| p1)); 2 * ns],
    ];
    out.push((0..2 * ns).map(|i| E::from((i % 2) as u64)).collect());
    out.push((0..2 * ns).map(|i| E::from(((i / ns.max(1) + i) % 2) as u64)).collect());
    for _ in 0..4 {
        out.push((0..2 * ns).map(|_| ext_from_coords(std::array::from_fn(|_| B::from(m.next() % super::k2::P)))).collect());
    }
    out
}

/// `ns` values of the edge set.
pub const CAUSAL_NS: &[usize] = &[0, 1, 2, 7, 12, 20];

/// H14: the mask codeword as a naive DFT of `[r | 0]` at the powers of the
/// size-`n_enc` root of unity, natural order; `None` on a bad shape.
pub fn mask_encode_model(r: &[E], m: usize, n_enc: usize) -> Option<Vec<E>> {
    use ark_ff::FftField;
    if m == 0 || r.len() < m || r.len() - m > m || n_enc != 2 * m {
        return None;
    }
    let w = B::get_root_of_unity(n_enc as u64)?;
    let mut wk = B::from(1u64);
    let mut out = Vec::with_capacity(n_enc);
    for _ in 0..n_enc {
        let (mut acc, mut x) = (E::from(0u64), B::from(1u64));
        for c in r {
            acc += ext_from_coords(ext_coords(c).map(|v| v * x));
            x *= wk;
        }
        out.push(acc);
        wk *= w;
    }
    Some(out)
}

/// The Merkle levels over `hash_mask_leaf` leaves: `levels[0]` = leaves, the
/// last = `[root]`, each node `hash_pair(left, right)`.
pub fn mask_levels_model(enc: &[E]) -> Vec<Vec<[u8; 32]>> {
    use zkml_reduction::hash_pcs::{hash_mask_leaf, hash_pair};
    let mut levels = vec![enc.iter().map(hash_mask_leaf).collect::<Vec<_>>()];
    while levels.last().map_or(0, |l| l.len()) > 1 {
        let cur = levels.last().map(|l| l.as_slice()).unwrap_or(&[]);
        let next = cur.chunks(2).map(|p| hash_pair(&p[0], p.get(1).unwrap_or(&p[0]))).collect();
        levels.push(next);
    }
    levels
}

/// H13: `out[j] = sum_i eq_row[i] * pad[i][j]`, the serial fold.
pub fn padcomb_model(pad: &[B], m_rows: usize, pad_cols: usize, eq_row: &[E]) -> Vec<E> {
    (0..pad_cols)
        .map(|j| (0..m_rows).fold(E::from(0u64), |a, i| a + eq_row[i] * crate::goldilocks::lift(pad[i * pad_cols + j])))
        .collect()
}

/// A mask row: `m + pad_cols` uniform extension elements, limbs 0 and p-1 first.
pub fn mask_row(m: usize, pad_cols: usize, seed: u64) -> Vec<E> {
    let p1 = B::from(super::k2::P - 1);
    let mut g = super::k2::Mix(seed);
    (0..m + pad_cols)
        .map(|i| match i {
            0 => ext_from_coords(std::array::from_fn(|j| if j == 0 { B::from(0u64) } else { p1 })),
            1 => crate::goldilocks::lift(p1),
            _ => ext_from_coords(std::array::from_fn(|_| B::from(g.next() % super::k2::P))),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_model_equals_the_pin_encoder_and_tree() {
        use crate::hash_pcs::{RsEncoder, build_tree};
        for m in [2usize, 4, 16, 64, 1024] {
            for pad_cols in [0usize, 1, m / 2] {
                let r = mask_row(m, pad_cols, 0x3a5c + (m * 31 + pad_cols) as u64);
                let n_enc = 2 * m;
                let enc_ref = RsEncoder::<B>::new(m);
                let mut scratch = vec![B::from(0u64); enc_ref.scratch_len()];
                let mut e = vec![vec![B::from(0u64); n_enc]; crate::goldilocks::EXT_DEGREE];
                for (i, ei) in e.iter_mut().enumerate() {
                    let c: Vec<B> = r.iter().map(|x| ext_coords(x)[i]).collect();
                    enc_ref.encode_into_padded(&c[..m], &c[m..], ei, &mut scratch);
                }
                let pin: Vec<E> = (0..n_enc).map(|j| ext_from_coords(std::array::from_fn(|i| e[i][j]))).collect();
                let model = mask_encode_model(&r, m, n_enc);
                assert_eq!(model.as_ref(), Some(&pin), "m={m} pad_cols={pad_cols}: codeword");
                let leaves = pin.iter().map(zkml_reduction::hash_pcs::hash_mask_leaf).collect();
                assert_eq!(mask_levels_model(&pin), build_tree(leaves), "m={m} pad_cols={pad_cols}: tree");
            }
        }
        assert_eq!(mask_encode_model(&mask_row(4, 5, 1), 4, 8), None, "pad longer than m");
        assert_eq!(mask_encode_model(&mask_row(4, 0, 1), 4, 9), None, "n_enc != 2m");
    }

    #[test]
    fn padcomb_model_equals_restrict_base_by_ext() {
        for (m_rows, pad_cols) in [(1usize, 1usize), (2, 1), (2, 2052), (64, 7)] {
            let pad = super::super::k2::sample_b(m_rows * pad_cols, 0x9c + m_rows as u64);
            let mut eq = super::super::k2::sample_e(m_rows, 0x9d + pad_cols as u64);
            eq[0] = E::from(0u64);
            let pin = crate::sumcheck_ext::restrict_base_by_ext(&pad, &eq, m_rows, pad_cols, true);
            assert_eq!(padcomb_model(&pad, m_rows, pad_cols, &eq), pin, "m_rows={m_rows} pad_cols={pad_cols}");
        }
    }

    fn pin(ns: usize, p: &[E]) -> E {
        zkml_reduction::resident::attn::sound::causal_mask_mle(ns, p)
    }

    #[test]
    fn dense_causal_model_equals_the_pin_closed_form() {
        for ns in 0..=DENSE_NS_MAX {
            for (t, p) in causal_points(ns, 0xca5 + ns as u64).iter().enumerate() {
                assert_eq!(causal_dense(ns, p), Some(pin(ns, p)), "ns={ns} point {t}");
            }
        }
    }

    #[test]
    fn dense_causal_model_on_the_cube_is_the_mask() {
        let mag = crate::goldilocks::lift(B::from(1u64 << 26));
        for ns in 1..=3usize {
            for j in 0..1usize << ns {
                for i in 0..1usize << ns {
                    let bits = |v: usize| (0..ns).map(move |k| E::from(((v >> k) & 1) as u64));
                    let p: Vec<E> = bits(j).chain(bits(i)).collect();
                    let want = if j > i { E::from(0u64) - mag } else { E::from(0u64) };
                    assert_eq!(causal_dense(ns, &p), Some(want), "ns={ns} j={j} i={i}");
                }
            }
        }
        assert_eq!(causal_dense(2, &[E::from(0u64); 3]), None);
    }
}
