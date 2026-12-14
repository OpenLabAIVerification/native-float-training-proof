#![cfg(test)]
use super::*;
use ark_ff::UniformRand;
use ark_std::test_rng;

fn rand_base(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<B> {
    (0..n).map(|_| B::rand(rng)).collect()
}
fn rand_ext(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| E::rand(rng)).collect()
}

/// GATE (training residency): a resident linear-layer backward + SGD step
/// computes grad_W, grad_x and the updated master W' bit-exactly (vs naive
/// references), its grad_W claim VERIFIES, and the residency invariant holds
/// on the backward pass — the ONLY H→D traffic is the one-time uploads
/// (x, W, grad_y) + the small eq-vectors + the per-round challenges, and the
/// ONLY D→H that counts as protocol traffic is the round-polys. The
/// gradients/master (grad_W, grad_x, W', xᵀ, Wᵀ) never cross the bus.
#[test]
fn resident_backward_verifies_and_stays_resident() {
    let mut rng = test_rng();
    for &(nv, iv, ov) in &[(4usize, 3usize, 4usize), (3, 5, 3), (5, 3, 2)] {
        let (n, d_in, d_out) = (1usize << nv, 1usize << iv, 1usize << ov);
        let x = rand_base(n * d_in, &mut rng);
        let w = rand_base(d_in * d_out, &mut rng);
        let grad_y = rand_base(n * d_out, &mut rng);
        let eq_f = rand_ext(d_in, &mut rng);
        let eq_g = rand_ext(d_in, &mut rng);
        let lr = B::from(7u64);

        // Ledger is read BEFORE the test-only result downloads, so recompute
        // it via a parallel run whose downloads we don't do. Simplest: assert
        // on the ledger fields that the protocol produced, by subtracting the
        // three result-download costs we know we added.
        let out = resident_linear_backward(&x, &w, &grad_y, &eq_f, &eq_g, nv, iv, ov, lr, b"resident-bwd");

        // Correctness vs independent references.
        let grad_w_ref = naive_gemm(&transpose(&x, n, d_in), &grad_y, d_in, n, d_out);
        let grad_x_ref = naive_gemm(&grad_y, &transpose(&w, d_in, d_out), n, d_out, d_in);
        let w_new_ref: Vec<B> = w.iter().zip(&grad_w_ref).map(|(&a, &g)| a - lr * g).collect();
        assert_eq!(out.grad_w, grad_w_ref, "grad_W mismatch ({nv},{iv},{ov})");
        assert_eq!(out.grad_x, grad_x_ref, "grad_x mismatch ({nv},{iv},{ov})");
        assert_eq!(out.w_new, w_new_ref, "master update mismatch ({nv},{iv},{ov})");
        assert!(out.verified, "grad_W claim must verify ({nv},{iv},{ov})");

        // Residency ledger. D→H = the ov round-polys (protocol) + the three
        // result reads the TEST added (grad_W, grad_x, W' — |·| base each).
        let result_d2h = (grad_w_ref.len() + grad_x_ref.len() + w_new_ref.len()) * BASE_ELEM_BYTES;
        assert_eq!(
            out.ledger.d2h_bytes,
            ov * 3 * EXT_ELEM_BYTES + result_d2h,
            "D→H = round-polys + the test-only result reads; NO intermediate crossed"
        );
        // H→D = one-time x + W + grad_y (base) + eq_f + eq_g (d_in ext each) +
        // ov challenges. xᵀ/Wᵀ/grad_W/grad_x/W' are all resident — never re-uploaded.
        let base_uploads = (n * d_in + d_in * d_out + n * d_out) * BASE_ELEM_BYTES;
        let expected_h2d = base_uploads + (2 * d_in) * EXT_ELEM_BYTES + ov * EXT_ELEM_BYTES;
        assert_eq!(out.ledger.h2d_bytes, expected_h2d, "H→D = one-time weights/acts + eq + challenges only");
    }
}

/// GATE (multi-layer training adjoint): a two-layer backward chain VERIFIES
/// layer 1's grad_W1 claim, computes grad_W1/grad_W2/grad_x0 + both master
/// updates bit-exactly, and the intermediate adjoint grad_x1 (layer 2's input
/// gradient feeding layer 1) NEVER crosses the bus — H→D is EXACTLY the
/// one-time uploads (x0,x1,W1,W2,grad_x2) + eq + challenges, D→H is EXACTLY the
/// d1 round-polys (results read via host_view, no bus cost).
#[test]
fn resident_two_layer_backward_chains_resident() {
    let mut rng = test_rng();
    for &(nv, d0, d1, d2) in &[(4usize, 3usize, 4usize, 3usize), (3, 5, 3, 4)] {
        let (n, s0, s1, s2) = (1usize << nv, 1usize << d0, 1usize << d1, 1usize << d2);
        let x0 = rand_base(n * s0, &mut rng);
        let x1 = rand_base(n * s1, &mut rng);
        let w1 = rand_base(s0 * s1, &mut rng);
        let w2 = rand_base(s1 * s2, &mut rng);
        let grad_x2 = rand_base(n * s2, &mut rng);
        let eq_f = rand_ext(s0, &mut rng);
        let eq_g = rand_ext(s0, &mut rng);
        let lr = B::from(3u64);

        let (out, gw2, w2_new) =
            resident_two_layer_backward(&x0, &x1, &w1, &w2, &grad_x2, &eq_f, &eq_g, nv, d0, d1, d2, lr, b"resident-bwd2");
        assert!(out.verified, "two-layer backward grad_W1 claim must verify ({nv},{d0},{d1},{d2})");

        // References: gx1 = grad_x2·W2ᵀ; gW2 = x1ᵀ·grad_x2; gW1 = x0ᵀ·gx1; gx0 = gx1·W1ᵀ.
        let gx1 = naive_gemm(&grad_x2, &transpose(&w2, s1, s2), n, s2, s1);
        let gw2_ref = naive_gemm(&transpose(&x1, n, s1), &grad_x2, s1, n, s2);
        let gw1_ref = naive_gemm(&transpose(&x0, n, s0), &gx1, s0, n, s1);
        let gx0_ref = naive_gemm(&gx1, &transpose(&w1, s0, s1), n, s1, s0);
        assert_eq!(out.grad_w, gw1_ref, "grad_W1 mismatch");
        assert_eq!(gw2, gw2_ref, "grad_W2 mismatch");
        assert_eq!(out.grad_x, gx0_ref, "grad_x0 mismatch");
        let w2_new_ref: Vec<B> = w2.iter().zip(&gw2_ref).map(|(&a, &g)| a - lr * g).collect();
        assert_eq!(w2_new, w2_new_ref, "W2 master update mismatch");

        // Clean residency ledger (host_view reads cost nothing).
        assert_eq!(out.ledger.d2h_bytes, d1 * 3 * EXT_ELEM_BYTES, "D→H = only grad_W1's round-polys");
        let base_uploads =
            (n * s0 + n * s1 + s0 * s1 + s1 * s2 + n * s2) * BASE_ELEM_BYTES;
        let expected_h2d = base_uploads + (2 * s0) * EXT_ELEM_BYTES + d1 * EXT_ELEM_BYTES;
        assert_eq!(
            out.ledger.h2d_bytes, expected_h2d,
            "H→D = one-time uploads + eq + challenges (grad_x1 adjoint never crosses)"
        );
    }
}

/// GATE (chain-ready): grad_x has the previous layer's input shape (n × d_in)
/// so it can feed layer L−1's backward resident — the multi-layer training
/// adjoint chains on-device, same as the forward `resident_two_layer`.
#[test]
fn resident_backward_grad_x_shape_chains() {
    let mut rng = test_rng();
    let (nv, iv, ov) = (4usize, 3usize, 5usize);
    let (n, d_in, d_out) = (1usize << nv, 1usize << iv, 1usize << ov);
    let x = rand_base(n * d_in, &mut rng);
    let w = rand_base(d_in * d_out, &mut rng);
    let grad_y = rand_base(n * d_out, &mut rng);
    let eq_f = rand_ext(d_in, &mut rng);
    let eq_g = rand_ext(d_in, &mut rng);

    let out = resident_linear_backward(&x, &w, &grad_y, &eq_f, &eq_g, nv, iv, ov, B::from(1u64), b"resident-bwd");
    assert_eq!(out.grad_x.len(), n * d_in, "grad_x must be n × d_in to chain to the previous layer");
    assert!(out.verified);
}
