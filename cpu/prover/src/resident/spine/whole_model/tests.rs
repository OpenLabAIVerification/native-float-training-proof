#![cfg(test)]
use super::*;
use ark_ff::UniformRand;
use ark_std::rand::Rng;
use ark_std::test_rng;

fn rand_base(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<B> {
    (0..n).map(|_| B::rand(rng)).collect()
}
fn rand_ext(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| E::rand(rng)).collect()
}

/// GATE (whole-model forward residency): an L-layer forward chain computes xL
/// bit-exactly (vs the naive reference), its final xL claim VERIFIES with the
/// ordinary verifier, and the residency invariant holds across the WHOLE stack:
/// H→D is EXACTLY x0 + the L one-time weights + eq_f + eq_g + the challenges,
/// and D→H is EXACTLY the round-polys — NO intermediate activation x1..xL ever
/// crosses the bus (results read via host_view, no bus cost). Parametrized over
/// L∈{3,4} and several dim sets.
#[test]
fn whole_model_forward_chains_resident() {
    let mut rng = test_rng();
    // (r0, dims=[k0..kL]); L = dims.len()-1 ∈ {3,4}.
    let cases: &[(usize, &[usize])] = &[
        (3, &[4, 3, 4, 3]),        // L=3
        (4, &[2, 5, 3, 4]),        // L=3
        (3, &[3, 4, 2, 5, 3]),     // L=4
        (2, &[4, 3, 4, 2, 4]),     // L=4
    ];
    for &(r0, dims) in cases {
        let l = dims.len() - 1;
        let x0 = rand_base((1 << r0) * (1 << dims[0]), &mut rng);
        let ws: Vec<Vec<B>> =
            (0..l).map(|i| rand_base((1 << dims[i]) * (1 << dims[i + 1]), &mut rng)).collect();
        let w_refs: Vec<&[B]> = ws.iter().map(|w| w.as_slice()).collect();
        let rows = 1usize << r0;
        let eq_f = rand_ext(rows, &mut rng);
        let eq_g = rand_ext(rows, &mut rng);

        let out = resident_whole_model_forward(&x0, &w_refs, &eq_f, &eq_g, r0, dims, b"resident-whole-fwd");
        assert!(out.verified, "forward xL claim must verify (r0={r0}, L={l})");

        // Bit-exact activation + claim vs independent naive references.
        let xl_ref = whole_model_forward_reference(&x0, &w_refs, r0, dims);
        assert_eq!(out.x_final, xl_ref, "xL mismatch (r0={r0}, L={l})");
        let s_ref = whole_model_forward_claim_reference(&x0, &w_refs, &eq_f, &eq_g, r0, dims);
        assert_eq!(out.rs.claimed_sum, s_ref, "xL claimed sum != reference (r0={r0}, L={l})");

        // Residency ledger: D→H = only the kL round-polys.
        let kl = dims[l];
        assert_eq!(out.ledger.d2h_bytes, kl * 3 * EXT_ELEM_BYTES, "D→H must be only round-polys");
        // H→D = x0 + all L weights (base) + eq_f + eq_g (rows ext) + kL challenges.
        let x0_len = (1usize << r0) * (1usize << dims[0]);
        let w_len: usize = (0..l).map(|i| (1usize << dims[i]) * (1usize << dims[i + 1])).sum();
        let expected_h2d =
            (x0_len + w_len) * BASE_ELEM_BYTES + (2 * rows) * EXT_ELEM_BYTES + kl * EXT_ELEM_BYTES;
        assert_eq!(
            out.ledger.h2d_bytes, expected_h2d,
            "H→D = x0 + one-time weights + eq + challenges only (x1..xL never cross)"
        );
    }
}

/// GATE (tamper): a corrupted forward claimed sum must be REJECTED — residency
/// preserves soundness, it doesn't just echo "accept".
#[test]
fn whole_model_forward_rejects_tampered_sum() {
    let mut rng = test_rng();
    let (r0, dims): (usize, &[usize]) = (3, &[4, 3, 4, 3]);
    let l = dims.len() - 1;
    let x0 = rand_base((1 << r0) * (1 << dims[0]), &mut rng);
    let ws: Vec<Vec<B>> = (0..l).map(|i| rand_base((1 << dims[i]) * (1 << dims[i + 1]), &mut rng)).collect();
    let w_refs: Vec<&[B]> = ws.iter().map(|w| w.as_slice()).collect();
    let eq_f = rand_ext(1 << r0, &mut rng);
    let eq_g = rand_ext(1 << r0, &mut rng);

    let out = resident_whole_model_forward(&x0, &w_refs, &eq_f, &eq_g, r0, dims, b"resident-whole-fwd");
    let mut vt = Transcript::new(b"resident-whole-fwd");
    let tampered = out.rs.claimed_sum + E::from(1u64);
    let bad = verify_ext(tampered, dims[l], &out.rs.proof, &mut vt);
    assert!(
        bad.is_none() || bad.map(|(_, e)| e != out.rs.f_final * out.rs.g_final).unwrap_or(true),
        "tampered forward claimed sum must not verify"
    );
}

// ---- SPINE gates (the resident_spine_bench's correctness anchor) ----------

/// Exact-dyadic activation buffer at `frac`: `mag·2^-frac`, alternating sign,
/// so `cast_values`/`cast_resident` is well-defined on it (mirrors the
/// `resident::spine::chain` cast gate's construction).
fn exact_dyadic(n: usize, frac: u32, rng: &mut impl ark_std::rand::Rng) -> Vec<B> {
    let scale = crate::wide::pow2::<B>(-(frac as i32));
    (0..n)
        .map(|i| {
            let m: u64 = rng.gen_range(0..(1u64 << 16));
            let v = B::from(m) * scale;
            if i % 2 == 0 { v } else { -v }
        })
        .collect()
}

/// GATE (SPINE residency, both paths): the whole-model forward+backward+SGD
/// spine — device-to-device (`resident=true`) AND per-op round-trip
/// (`resident=false`) — computes the identical `x_final`/`grad_x0`/`grad_W`/
/// `W'`/boundary-cast bit-for-bit (vs the independent naive+`cast_values`
/// reference), and BOTH proven claims (forward `x_L`, backward `grad_W1`)
/// VERIFY with the ordinary verifier on either path. AND the ledger shows the
/// residency win precisely: the resident path's D→H is ONLY the two
/// sum-checks' round-polys (no O(2ⁿ) buffer comes back), and the per-op path
/// moves strictly more — by EXACTLY twice the total witness-tensor bytes it
/// round-trips (each crosses once D→H + once H→D), the traffic residency
/// eliminates.
#[test]
fn spine_verifies_bitexact_and_ledger_shows_residency() {
    let mut rng = test_rng();
    let frac = 12u32;
    // (r0, dims); each dims alternates a "wide" ff dim — a small MLP-shaped
    // stack, the same shape family the real-dim bench uses (nm/nf alternating).
    let cases: &[(usize, &[usize])] = &[
        (2, &[3, 4, 3]),        // L=2
        (3, &[3, 4, 3, 4, 3]),  // L=4 (up/down MLP blocks)
        (2, &[4, 3, 5, 3]),     // L=3
    ];
    for &(r0, dims) in cases {
        let l = dims.len() - 1;
        let x0 = exact_dyadic((1 << r0) * (1 << dims[0]), frac, &mut rng);
        let ws: Vec<Vec<B>> =
            (0..l).map(|i| rand_base((1 << dims[i]) * (1 << dims[i + 1]), &mut rng)).collect();
        let w_refs: Vec<&[B]> = ws.iter().map(|w| w.as_slice()).collect();
        let grad_xl = rand_base((1 << r0) * (1 << dims[l]), &mut rng);
        let eq_ff = rand_ext(1 << r0, &mut rng);
        let eq_fg = rand_ext(1 << r0, &mut rng);
        let eq_bf = rand_ext(1 << dims[0], &mut rng);
        let eq_bg = rand_ext(1 << dims[0], &mut rng);
        let lr = B::from(5u64);

        let (xf_r, fwd_r, gx0_r, gw_r, wn_r, bwd_r, cast_r) = whole_model_spine_reference(
            &x0, frac, &w_refs, &grad_xl, &eq_ff, &eq_fg, &eq_bf, &eq_bg, r0, dims, lr,
        );

        let res = resident_whole_model_spine(
            &x0, frac, &w_refs, &grad_xl, &eq_ff, &eq_fg, &eq_bf, &eq_bg, r0, dims, lr, true,
            b"spine",
        );
        let per = resident_whole_model_spine(
            &x0, frac, &w_refs, &grad_xl, &eq_ff, &eq_fg, &eq_bf, &eq_bg, r0, dims, lr, false,
            b"spine",
        );

        for (tag, o) in [("resident", &res), ("per-op", &per)] {
            assert!(o.fwd_verified, "{tag}: forward xL claim must verify (r0={r0},L={l})");
            assert!(o.bwd_verified, "{tag}: backward grad_W1 claim must verify (r0={r0},L={l})");
            assert_eq!(o.x_final, xf_r, "{tag}: x_final mismatch");
            assert_eq!(o.cast_reembed, cast_r, "{tag}: boundary cast mismatch");
            assert_eq!(o.grad_x0, gx0_r, "{tag}: grad_x0 mismatch");
            assert_eq!(o.grad_w, gw_r, "{tag}: grad_W mismatch");
            assert_eq!(o.w_new, wn_r, "{tag}: master update mismatch");
            assert_eq!(o.fwd_rs.claimed_sum, fwd_r, "{tag}: forward claim != reference");
            assert_eq!(o.bwd_rs.claimed_sum, bwd_r, "{tag}: backward claim != reference");
        }

        // Residency invariant: the resident path's D→H is ONLY the two
        // sum-checks' round-polys (fwd has dims[L] rounds, bwd dims[1]).
        let rounds = dims[l] + dims[1];
        assert_eq!(
            res.ledger.d2h_bytes,
            rounds * 3 * EXT_ELEM_BYTES,
            "resident D→H must be only the round-polys (r0={r0},L={l})"
        );

        // The per-op path round-trips (D→H + H→D) each witness tensor: the
        // boundary cast output, every forward GEMM output, and every backward
        // grad_W / grad_x. Difference = exactly 2× those bytes.
        let mut rt_elems = (1usize << r0) * (1usize << dims[0]); // cast output x0'
        for i in 0..l {
            rt_elems += (1usize << r0) * (1usize << dims[i + 1]); // fwd GEMM out
        }
        for j in 1..=l {
            let i = j - 1;
            rt_elems += (1usize << dims[i]) * (1usize << dims[i + 1]); // grad_W
            rt_elems += (1usize << r0) * (1usize << dims[i]); // grad_x
        }
        let extra = per.ledger.total_bytes() - res.ledger.total_bytes();
        assert_eq!(
            extra,
            2 * rt_elems * BASE_ELEM_BYTES,
            "per-op excess must equal 2× the round-tripped witness bytes (r0={r0},L={l})"
        );
        assert!(
            per.ledger.total_bytes() > res.ledger.total_bytes(),
            "resident must move strictly less than per-op"
        );
    }
}

/// GATE (tamper): a corrupted SPINE forward claim must be REJECTED — residency
/// preserves soundness on the whole forward+backward+SGD chain.
#[test]
fn spine_rejects_tampered_forward_claim() {
    let mut rng = test_rng();
    let (r0, dims): (usize, &[usize]) = (2, &[3, 4, 3]);
    let l = dims.len() - 1;
    let frac = 12u32;
    let x0 = exact_dyadic((1 << r0) * (1 << dims[0]), frac, &mut rng);
    let ws: Vec<Vec<B>> = (0..l).map(|i| rand_base((1 << dims[i]) * (1 << dims[i + 1]), &mut rng)).collect();
    let w_refs: Vec<&[B]> = ws.iter().map(|w| w.as_slice()).collect();
    let grad_xl = rand_base((1 << r0) * (1 << dims[l]), &mut rng);
    let eq_ff = rand_ext(1 << r0, &mut rng);
    let eq_fg = rand_ext(1 << r0, &mut rng);
    let eq_bf = rand_ext(1 << dims[0], &mut rng);
    let eq_bg = rand_ext(1 << dims[0], &mut rng);

    let out = resident_whole_model_spine(
        &x0, frac, &w_refs, &grad_xl, &eq_ff, &eq_fg, &eq_bf, &eq_bg, r0, dims, B::from(5u64), true,
        b"spine",
    );
    let mut vt = Transcript::new(b"spine");
    let tampered = out.fwd_rs.claimed_sum + E::from(1u64);
    let bad = verify_ext(tampered, dims[l], &out.fwd_rs.proof, &mut vt);
    assert!(
        bad.is_none() || bad.map(|(_, e)| e != out.fwd_rs.f_final * out.fwd_rs.g_final).unwrap_or(true),
        "tampered spine forward claim must not verify"
    );
}
