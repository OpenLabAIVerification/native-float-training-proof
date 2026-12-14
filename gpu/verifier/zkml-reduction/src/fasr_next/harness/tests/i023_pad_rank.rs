//! I-023 (2611.29188 / Ziv S-II-A): Exact F_p-rank surjectivity tests for
//! base-field pad and mask evaluation maps at GF(p^3) (`Gl3`).
//!
//! For perfect hiding of `K` extension-field (`E = GF(p^3)`) evaluations from
//! base-field (`F_p`) mask/pad variables, the F_p-linear evaluation matrix
//! `Phi: F_p^N -> E^K ~= F_p^(3K)` MUST have full rank `3K` (surjective).
//! Verifies C2' H1-K3, C2' H1-K3E, C2' data-row pad + RS leaf openings, and
//! MSC form D blocks, with planted rank-deficient positive controls.

use super::*;
use ark_ff::{Field, One, Zero};
use crate::fasr_next::c2p::gl;
use crate::fasr_next::c2p::msc::{
    MSC_BLOCK, block_offset, block_terms, block_weights_from_terms,
};
use crate::fasr_next::c2p::pcs::{
    CommitCfg, ORACLE_MAIN, Shape, ZK_MASK_CLAIMS, ZK_MASK_LOG_M, ZK_PAD_COEFFS, pad_slot_start,
    zk_point,
};
use crate::fasr_next::field::gl3::Gl3;
use crate::goldilocks::eq_weights_serial;

/// Exact rank of an `m x n` matrix over base field `B` (Goldilocks) by RREF.
fn rref_rank_fp(rows: &mut [Vec<B>]) -> usize {
    if rows.is_empty() {
        return 0;
    }
    let ncols = rows[0].len();
    let mut rank = 0usize;
    for col in 0..ncols {
        let Some(piv) = (rank..rows.len()).find(|&r| rows[r][col] != B::zero()) else {
            continue;
        };
        rows.swap(rank, piv);
        let inv = rows[rank][col].inverse().expect("nonzero pivot");
        for c in col..ncols {
            rows[rank][c] *= inv;
        }
        for r in (rank + 1)..rows.len() {
            let f = rows[r][col];
            if f == B::zero() {
                continue;
            }
            for c in col..ncols {
                let v = rows[rank][c];
                rows[r][c] -= f * v;
            }
        }
        rank += 1;
        if rank == rows.len() {
            break;
        }
    }
    rank
}

/// Frobenius endomorphism `z -> z^p` on `Gl3`.
fn frob_gl3(z: Gl3) -> Gl3 {
    let mut f = z;
    f.frobenius_map_in_place(1);
    debug_assert_eq!(f, z.pow([P]));
    f
}

/// Append the 3 F_p coordinate rows of `sum_x w[x] * cell[x] in Gl3` for
/// base-field variables `cell[0..n_vars]`.
fn push_gl3_fp_rows(mat: &mut Vec<Vec<B>>, weights: &[Gl3]) {
    let n = weights.len();
    for coord in 0..3 {
        let mut row = Vec::with_capacity(n);
        for w in weights {
            row.push(w.coords()[coord]);
        }
        mat.push(row);
    }
}

/// Append the 3 F_p coordinate rows of `sum_x w[x] * cell_e[x] in Gl3` for
/// E-valued cells `cell_e[x] = c_0 + c_1 X + c_2 X^2` (3 F_p vars per cell).
fn push_gl3_e_rows(mat: &mut Vec<Vec<B>>, weights: &[Gl3]) {
    let basis = [Gl3::basis(0), Gl3::basis(1), Gl3::basis(2)];
    let n = weights.len();
    for coord in 0..3 {
        let mut row = Vec::with_capacity(3 * n);
        for &w in weights {
            for &b in &basis {
                row.push((w * b).coords()[coord]);
            }
        }
        mat.push(row);
    }
}

/// Generic non-Boolean, non-conjugate `Gl3` point from deterministic seed.
fn gen_gl3_point(seed: u64, len: usize) -> Vec<Gl3> {
    pts::<Gl3>(seed, len)
}

/// Build the F_p evaluation matrix for a base-field multilinear map.
fn mle_fp_matrix(points: &[Vec<Gl3>]) -> Vec<Vec<B>> {
    let mut mat = Vec::with_capacity(3 * points.len());
    for pt in points {
        let eq = eq_weights_serial(pt);
        push_gl3_fp_rows(&mut mat, &eq);
    }
    mat
}

/// Build the joint C2' H1-K3 matrix: `mask_points` on `ell + 2` vars plus the
/// `m = 4` row-value MLE openings at `r_red` (layout `cell[j + 4 * i]`).
fn h1k3_joint_matrix(ell: u32, mask_points: &[Vec<Gl3>], r_red: &[Gl3]) -> Vec<Vec<B>> {
    let log_m = ZK_MASK_LOG_M;
    let m = 1usize << log_m;
    let log_n = ell + log_m;
    let n_cells = 1usize << log_n;
    let mut mat = Vec::new();
    for pt in mask_points {
        let eq = eq_weights_serial(pt);
        assert_eq!(eq.len(), n_cells);
        push_gl3_fp_rows(&mut mat, &eq);
    }
    let eq_r = eq_weights_serial(r_red);
    assert_eq!(eq_r.len(), 1usize << ell);
    for j in 0..m {
        let mut w = vec![Gl3::zero(); n_cells];
        for (i, &ei) in eq_r.iter().enumerate() {
            w[j + m * i] = ei;
        }
        push_gl3_fp_rows(&mut mat, &w);
    }
    mat
}

/// Build the joint C2' H1-K3E matrix (`m = 2` rows of E-valued cells):
/// `mask_points` on `ell + 1` vars plus 2 row-value openings at `r_red`.
fn h1k3e_joint_matrix(ell: u32, mask_points: &[Vec<Gl3>], r_red: &[Gl3]) -> Vec<Vec<B>> {
    let m = 2usize;
    let log_n = ell + 1;
    let n_cells = 1usize << log_n;
    let mut mat = Vec::new();
    for pt in mask_points {
        let eq = eq_weights_serial(pt);
        assert_eq!(eq.len(), n_cells);
        push_gl3_e_rows(&mut mat, &eq);
    }
    let eq_r = eq_weights_serial(r_red);
    assert_eq!(eq_r.len(), 1usize << ell);
    for j in 0..m {
        let mut w = vec![Gl3::zero(); n_cells];
        for (i, &ei) in eq_r.iter().enumerate() {
            w[j + m * i] = ei;
        }
        push_gl3_e_rows(&mut mat, &w);
    }
    mat
}

/// I-023 (C2' masks and data-row pads): H1-K3 mask + row openings, H1-K3E mask
/// + row openings, and data-row pad + RS leaf openings achieve full F_p-rank,
/// while Hamming-shell, Frobenius, duplicate, and undersized controls drop it.
#[test]
fn i023_c2p_mask_and_data_pad_rank_surjectivity_with_controls() {
    // 0. Control on constant-coord symmetry: for n < 8 (e.g. ell = 4, n = 6),
    // zk_point(k, n) depends only on Hamming weight (n + 1 = 7 shells < 9).
    let mpts_small: Vec<Vec<Gl3>> = (0..ZK_MASK_CLAIMS)
        .map(|k| zk_point::<Gl3>(k, 4 + ZK_MASK_LOG_M))
        .collect();
    let mut small_mat = mle_fp_matrix(&mpts_small);
    assert_eq!(
        rref_rank_fp(&mut small_mat),
        7,
        "CONTROL: n=6 constant-coord zk_point has only 7 Hamming shells < 9"
    );

    // 1. C2' H1-K3 base-field mask at real zk_point(0..3, n) for ell = 6, 7
    // (n = 8, 9 >= 8; production enforces ell_max >= 25, n = 27).
    for ell in [6u32, 7u32] {
        let log_n = ell + ZK_MASK_LOG_M;
        let mpts: Vec<Vec<Gl3>> = (0..ZK_MASK_CLAIMS)
            .map(|k| zk_point::<Gl3>(k, log_n))
            .collect();

        // Real mask points: non-Boolean, pairwise non-Frobenius-conjugate.
        for (a, pa) in mpts.iter().enumerate() {
            assert!(
                pa.iter().any(|&z| z != Gl3::zero() && z != Gl3::one()),
                "zk_point({a}) must be non-Boolean"
            );
            let fp: Vec<Gl3> = pa.iter().map(|&z| frob_gl3(z)).collect();
            let fp2: Vec<Gl3> = fp.iter().map(|&z| frob_gl3(z)).collect();
            for (b, pb) in mpts.iter().enumerate() {
                if a != b {
                    assert_ne!(pb, pa);
                    assert_ne!(pb, &fp, "zk_point({b}) must not be Frob(zk_point({a}))");
                    assert_ne!(pb, &fp2, "zk_point({b}) must not be Frob^2(zk_point({a}))");
                }
            }
        }

        // Mask claims alone: rank 9 / 9.
        let mut mask_mat = mle_fp_matrix(&mpts);
        assert_eq!(rref_rank_fp(&mut mask_mat), 9, "ell={ell}: H1-K3 mask rank");

        // Joint mask claims + 4 row evaluations at generic r_red: rank 21 / 21.
        let r_red = gen_gl3_point(0xC201 + ell as u64, ell as usize);
        let mut joint = h1k3_joint_matrix(ell, &mpts, &r_red);
        assert_eq!(rref_rank_fp(&mut joint), 21, "ell={ell}: H1-K3 joint rank");

        // Control: replace zk_point(1) with Frob(zk_point(0)) -> collapse.
        let mut bad_mpts = mpts.clone();
        bad_mpts[1] = mpts[0].iter().map(|&z| frob_gl3(z)).collect();
        let mut bad_mask = mle_fp_matrix(&bad_mpts);
        assert_eq!(
            rref_rank_fp(&mut bad_mask),
            6,
            "CONTROL: Frobenius conjugate mask point collapses H1-K3 rank 9 -> 6"
        );
        let mut bad_joint = h1k3_joint_matrix(ell, &bad_mpts, &r_red);
        assert_eq!(
            rref_rank_fp(&mut bad_joint),
            18,
            "CONTROL: Frobenius conjugate collapses H1-K3 joint rank 21 -> 18"
        );
    }

    // 2. C2' H1-K3E E-valued mask (m = 2 rows, ell = 4): rank 15 / 15.
    let ell_e = 4u32;
    let mpts_e: Vec<Vec<Gl3>> = (0..ZK_MASK_CLAIMS)
        .map(|k| zk_point::<Gl3>(k, ell_e + 1))
        .collect();
    let r_red_e = gen_gl3_point(0xC2E0, ell_e as usize);
    let mut joint_e = h1k3e_joint_matrix(ell_e, &mpts_e, &r_red_e);
    assert_eq!(rref_rank_fp(&mut joint_e), 15, "H1-K3E joint rank must be 15");

    // Control: duplicate mask point collapses H1-K3E rank 15 -> 12.
    let mut dup_e = mpts_e.clone();
    dup_e[2] = dup_e[0].clone();
    let mut bad_e = h1k3e_joint_matrix(ell_e, &dup_e, &r_red_e);
    assert_eq!(
        rref_rank_fp(&mut bad_e),
        12,
        "CONTROL: duplicate mask point collapses H1-K3E rank 15 -> 12"
    );

    // 3. C2' data-row pad map (ZK_PAD_COEFFS = 256, ell = 9, d = 11):
    // 1 Gl3 reduction MLE (3 F_p rows) + q0 = 64 RS leaves -> rank 67 / 67.
    let ell_d = 9u32;
    let d_rs = ell_d + 2; // rate 1/4 coset domain
    let shape = Shape { log_n: ell_d, log_m: 0 };
    let cfg = CommitCfg {
        layer: 0,
        oracle: ORACLE_MAIN,
        salted: true,
        zk: true,
        zk_e: false,
    };
    let start = pad_slot_start(shape, cfg) as usize;
    let n_row = 1usize << ell_d;
    assert_eq!(n_row - start, ZK_PAD_COEFFS);

    let r_data = gen_gl3_point(0xD47A, ell_d as usize);
    let eq_data = eq_weights_serial(&r_data);
    let q0 = 64usize;
    let build_pad_mat = |pad_start: usize| -> Vec<Vec<B>> {
        let npad = n_row - pad_start;
        let mut mat = Vec::with_capacity(3 + q0);
        push_gl3_fp_rows(&mut mat, &eq_data[pad_start..n_row]);
        for q in 0..q0 {
            let x = B::from(gl::point(d_rs, (q * 17) as u64 % (1u64 << d_rs)));
            let mut xp = x.pow([pad_start as u64]);
            let mut row = Vec::with_capacity(npad);
            for _ in 0..npad {
                row.push(xp);
                xp *= x;
            }
            mat.push(row);
        }
        mat
    };

    let mut pad_mat = build_pad_mat(start);
    assert_eq!(
        rref_rank_fp(&mut pad_mat),
        3 + q0,
        "C2' data-row pad map must have full rank 3 + q0 = {}",
        3 + q0
    );

    // Planted control: shrinking pad slot below 3 + q0 forces rank deficiency.
    let mut short_mat = build_pad_mat(n_row - 60);
    let short_rank = rref_rank_fp(&mut short_mat);
    assert!(
        short_rank <= 60 && short_rank < 3 + q0,
        "CONTROL: undersized pad slot must be rank-deficient ({short_rank} < {})",
        3 + q0
    );

    println!(
        "I023_C2P_PAD_RANK_PASS h1k3=21/21 h1k3e=15/15 data_pad={}/{} controls=3/3",
        3 + q0,
        3 + q0
    );
}

/// Build the F_p evaluation matrix of one MSC form D block (16 base-field
/// cells -> `(R(0), R(1), <s, pw(g)>) in Gl3^3`, 9 F_p rows).
fn msc_block_matrix(g: Gl3, total_cells: usize, base: usize) -> Vec<Vec<B>> {
    let w0 = block_weights_from_terms(&block_terms(Gl3::zero()));
    let w1 = block_weights_from_terms(&block_terms(Gl3::one()));
    let wg = block_weights_from_terms(&block_terms(g));
    let mut mat = Vec::with_capacity(9);
    for w in [&w0, &w1, &wg] {
        let mut full = vec![Gl3::zero(); total_cells];
        for (i, &wi) in w.iter().enumerate() {
            full[base + i] = wi;
        }
        push_gl3_fp_rows(&mut mat, &full);
    }
    mat
}

/// I-023 (MSC form D): single-round generic `g` (1-term) and `g = -1` (4-term)
/// blocks achieve rank `9 / 9`, multi-round `block_offset` achieves `9k / 9k`,
/// while colliding `g in {0, 1}` or colliding block offsets drop rank.
#[test]
fn i023_msc_form_d_pad_rank_surjectivity_with_controls() {
    let g_gen = Gl3::from_coords(&[B::from(5u64), B::from(11u64), B::from(23u64)]).unwrap();
    let g_neg1 = -Gl3::one();
    assert_eq!(block_terms(g_gen).len(), 1);
    assert_eq!(block_terms(g_neg1).len(), 4);

    // 1. Single-round full rank 9/9 for both 1-term and 4-term branches.
    let mut m_gen = msc_block_matrix(g_gen, MSC_BLOCK as usize, 0);
    assert_eq!(rref_rank_fp(&mut m_gen), 9, "MSC generic g rank 9/9");
    let mut m_neg1 = msc_block_matrix(g_neg1, MSC_BLOCK as usize, 0);
    assert_eq!(rref_rank_fp(&mut m_neg1), 9, "MSC g = -1 (4-term) rank 9/9");

    // 2. Multi-round disjointness via real block_offset(0..4): rank 36/36.
    let rounds = 4usize;
    let base0 = block_offset(0);
    let span = (block_offset(rounds as u64) - base0) as usize;
    let gs = [
        g_gen,
        g_neg1,
        Gl3::from_coords(&[B::from(3u64), B::from(7u64), B::from(13u64)]).unwrap(),
        Gl3::from_coords(&[B::from(19u64), B::from(29u64), B::from(37u64)]).unwrap(),
    ];
    let mut multi = Vec::new();
    for (r, &g) in gs.iter().enumerate() {
        let off = (block_offset(r as u64) - base0) as usize;
        multi.extend(msc_block_matrix(g, span, off));
    }
    assert_eq!(rref_rank_fp(&mut multi), 9 * rounds, "MSC 4-round rank 36/36");

    // 3. Control A: closing challenge g = 0 or g = 1 collapses rank 9 -> 6.
    for (name, g_bad) in [("g = 0", Gl3::zero()), ("g = 1", Gl3::one())] {
        let mut mb = msc_block_matrix(g_bad, MSC_BLOCK as usize, 0);
        assert_eq!(
            rref_rank_fp(&mut mb),
            6,
            "CONTROL: MSC {name} must collapse rank 9 -> 6"
        );
    }

    // 4. Control B: colliding block offset across 2 rounds collapses 18 -> 9.
    let mut collide = Vec::new();
    collide.extend(msc_block_matrix(g_gen, MSC_BLOCK as usize, 0));
    collide.extend(msc_block_matrix(g_gen, MSC_BLOCK as usize, 0));
    assert_eq!(
        rref_rank_fp(&mut collide),
        9,
        "CONTROL: colliding MSC block offset collapses 2-round rank 18 -> 9"
    );

    println!("I023_MSC_PAD_RANK_PASS single=9/9 neg1=9/9 multi=36/36 controls=3/3");
}

/// I-023 (Ziv S-II-A positive controls): every known base-field pad rank trap
/// (Boolean point, Frobenius conjugate pair, shared reduced part, Boolean-slice
/// capacity overflow `3m > 2^d`) is caught by exact F_p-rank deficiency.
#[test]
fn i023_ziv_base_field_pad_degeneracy_positive_controls() {
    // 1. Boolean point z in {0, 1}^4 -> rank 1 < 3.
    let z_bool = vec![Gl3::zero(), Gl3::one(), Gl3::zero(), Gl3::one()];
    let mut m_bool = mle_fp_matrix(&[z_bool]);
    assert_eq!(rref_rank_fp(&mut m_bool), 1, "CONTROL 1: Boolean point rank = 1 < 3");

    // 2. Frobenius conjugate pair (z, z^p) on nu = 4 -> rank 3 < 6 (z != z^p).
    let z = gen_gl3_point(0xF80B, 4);
    let z_frob: Vec<Gl3> = z.iter().map(|&c| frob_gl3(c)).collect();
    assert_ne!(z, z_frob, "z and Frob(z) must be distinct points");
    let mut m_frob = mle_fp_matrix(&[z, z_frob]);
    assert_eq!(rref_rank_fp(&mut m_frob), 3, "CONTROL 2: Frob pair rank = 3 < 6");

    // 3. Ziv S-II-A nu = 2 counterexample: (0, a), (0, b) -> rank <= 2 < 6.
    let a = Gl3::from_coords(&[B::from(2u64), B::from(5u64), B::from(9u64)]).unwrap();
    let b = Gl3::from_coords(&[B::from(3u64), B::from(7u64), B::from(11u64)]).unwrap();
    let mut m_ziv = mle_fp_matrix(&[vec![Gl3::zero(), a], vec![Gl3::zero(), b]]);
    let r_ziv = rref_rank_fp(&mut m_ziv);
    assert_eq!(r_ziv, 2, "CONTROL 3: Ziv nu=2 (0,a),(0,b) rank = 2 < 6");

    // 4. Common Boolean slice capacity overflow: 3 points in a d=3 Boolean
    // slice of nu=5 have 3*3 = 9 > 2^3 = 8 -> rank <= 8 < 9; lifting 1 coord
    // off the Boolean slice restores full rank 9 / 9.
    let mut p0 = gen_gl3_point(0x5100, 3);
    let mut p1 = gen_gl3_point(0x5101, 3);
    let mut p2 = gen_gl3_point(0x5102, 3);
    p0.extend([Gl3::zero(), Gl3::one()]);
    p1.extend([Gl3::zero(), Gl3::one()]);
    p2.extend([Gl3::zero(), Gl3::one()]);
    let mut m_slice = mle_fp_matrix(&[p0.clone(), p1.clone(), p2.clone()]);
    let r_slice = rref_rank_fp(&mut m_slice);
    assert_eq!(r_slice, 8, "CONTROL 4: d=3 slice caps 3 points at rank 8 < 9");

    // Lifting p2 off the Boolean slice restores full rank 9/9.
    p2[3] = Gl3::basis(1);
    let mut m_lifted = mle_fp_matrix(&[p0, p1, p2]);
    assert_eq!(rref_rank_fp(&mut m_lifted), 9, "lifted 3 points restore rank 9/9");

    println!("I023_ZIV_CONTROLS_PASS bool=1/3 frob=3/6 ziv_nu2=2/6 slice_cap=8/9 lifted=9/9");
}
