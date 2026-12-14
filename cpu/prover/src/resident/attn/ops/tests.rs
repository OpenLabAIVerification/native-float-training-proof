#![cfg(test)]
use super::*;
use crate::stark::requant_ext::round_div_i128;
use crate::wide::pow2;

// ── √d scale: the affine model IS the forward's scaled-score formula ───────
#[test]
fn gl_affine_model_matches_forward_scale() {
    // A representative √d exponent (d_head = 64 ⇒ 1/√d = 2^-3) and a spread of
    // scores + a causal-mask column (0 for kept, a large negative dyadic for
    // masked-out), the exact shape the forward feeds `scaled`.
    for half in [1u32, 3, 6] {
        let c = pow2::<B>(-(half as i32));
        let s = 8usize;
        let mut scores = Vec::with_capacity(s * s);
        let mut mask = Vec::with_capacity(s * s);
        for i in 0..s {
            for j in 0..s {
                // scores: signed dyadic at frac 16, both signs.
                let raw = (i as i64 * 37 - j as i64 * 91 + 5) * 1024;
                scores.push(if raw >= 0 {
                    wide::fixed_point_to_field::<B>(false, raw as u64, 16)
                } else {
                    wide::fixed_point_to_field::<B>(true, (-raw) as u64, 16)
                });
                // causal mask: 0 on/below diagonal, large negative above.
                mask.push(if j <= i {
                    B::from(0u64)
                } else {
                    -wide::fixed_point_to_field::<B>(false, 1u64 << 40, 0)
                });
            }
        }
        // CPU oracle: the exact inline formula from the forward.
        let oracle: Vec<B> =
            (0..s * s).map(|k| scores[k] * pow2::<B>(-(half as i32)) + mask[k]).collect();
        let model = gl_affine_model(&scores, c, &mask);
        assert_eq!(model, oracle, "affine √d scale must equal scores·2^-½ + mask");
    }
}

// ── softmax rowsum: u128 accumulate over the committed exp integers ────────
#[test]
fn rowsum_model_matches_forward_sum() {
    let (rows, cols) = (5usize, 7usize);
    // exp integers in the fixed-point range the wide-exp table emits (≤ 2^40),
    // including the max-row's exact 1.0 = 2^40 and underflow-to-0.
    let mut exp = vec![0u64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            exp[r * cols + c] = match (r + c) % 4 {
                0 => 1u64 << 40,                    // exp(0) = 1.0 fixed-point
                1 => 0,                              // underflow
                2 => ((r * 131 + c * 17) as u64) << 20,
                _ => (r as u64 + 1) * 999_983,
            };
        }
    }
    // CPU oracle: exactly `sum_exp_raw[i] += e as u128`.
    let oracle: Vec<u128> =
        (0..rows).map(|r| (0..cols).map(|c| exp[r * cols + c] as u128).sum()).collect();
    let model = rowsum_u128_model(&exp, rows, cols);
    assert_eq!(model, oracle, "rowsum must equal the forward Σexp (u128)");
    // lo/hi packing round-trips.
    for &v in &model {
        let (lo, hi) = u128_to_lo_hi(v);
        assert_eq!(((hi as u128) << 64) | lo as u128, v);
    }
}

// ── softmax requant: the round_div witness IS prove_softmax_requant_matrix_ext ─
#[test]
fn requant_model_matches_round_div_witness() {
    let (rows, cols) = (4usize, 6usize);
    let up = 5u32;
    // Per-row denominators (> 0, < 2^62 as the caller guarantees).
    let d_int: Vec<u128> = (0..rows).map(|r| (r as u128 + 1) * 1_000_003 + 7).collect();
    // Signed numerators spanning both signs and a wide magnitude range.
    let numerator_int: Vec<i128> = (0..rows * cols)
        .map(|i| (i as i128 * 2_500_037 - 3_000_000_000) * (if i % 3 == 0 { -1 } else { 1 }))
        .collect();
    // CPU oracle: the exact witness loop from prove_softmax_requant_matrix_ext.
    let oracle: Vec<RequantCell> = (0..rows * cols)
        .map(|i| {
            let di = d_int[i / cols] as i128;
            let n_scaled = numerator_int[i].checked_shl(up).unwrap();
            let qc = round_div_i128(n_scaled, di);
            let r = n_scaled - qc * di;
            RequantCell {
                q_sign: qc < 0,
                q_mag: qc.unsigned_abs() as u64,
                rem_sign: r < 0,
                rem_mag: r.unsigned_abs() as u64,
            }
        })
        .collect();
    let model = requant_round_div_model(&numerator_int, &d_int, up, rows, cols);
    assert_eq!(model, oracle, "requant round_div witness must match the CPU prover");
    // The reassembled field q equals the prover's `B::from(qc)` convention, and
    // every remainder is within the round-to-nearest margin |rem| ≤ D_row/2.
    for (i, cell) in model.iter().enumerate() {
        let qc = round_div_i128(numerator_int[i].checked_shl(up).unwrap(), d_int[i / cols] as i128);
        let want_q = if qc >= 0 { B::from(qc as u64) } else { -B::from((-qc) as u64) };
        assert_eq!(requant_q_field(cell), want_q, "reassembled q field");
        assert!(2 * (cell.rem_mag as u128) <= d_int[i / cols], "|rem| ≤ D/2");
    }
    // i128 lo/hi packing round-trips (the FFI contract).
    for &n in &numerator_int {
        let (lo, hi) = i128_to_lo_hi(n);
        assert_eq!((((hi as u128) << 64) | lo as u128) as i128, n);
    }
}

// ── dsoftmax rowdot: per-row ⟨p, grad_p⟩ IS prove_dsoftmax_matrix_ext's dot ─
#[test]
fn rowdot_model_matches_dsoftmax_dot() {
    use ark_std::{test_rng, UniformRand};
    let mut rng = test_rng();
    let (rows, cols) = (6usize, 8usize);
    let p: Vec<B> = (0..rows * cols).map(|_| B::rand(&mut rng)).collect();
    let gp: Vec<B> = (0..rows * cols).map(|_| B::rand(&mut rng)).collect();
    // CPU oracle: exactly the `dot` in prove_dsoftmax_matrix_ext.
    let oracle: Vec<B> = (0..rows)
        .map(|r| (0..cols).map(|c| p[r * cols + c] * gp[r * cols + c]).sum())
        .collect();
    let model = gl_rowdot_model(&p, &gp, rows, cols);
    assert_eq!(model, oracle, "dsoftmax rowdot must equal the CPU per-row ⟨p,grad_p⟩");
}
