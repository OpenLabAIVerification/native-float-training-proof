#![cfg(test)]
use super::*;
use crate::gpu_pipeline::{BASE_ELEM_BYTES, EXT_ELEM_BYTES};
use ark_ff::UniformRand;
use ark_std::rand::Rng;
use ark_std::test_rng;

fn rand_base(n: usize, rng: &mut impl Rng) -> Vec<B> {
    (0..n).map(|_| B::rand(rng)).collect()
}
fn rand_ext(n: usize, rng: &mut impl Rng) -> Vec<E> {
    (0..n).map(|_| E::rand(rng)).collect()
}
/// Exact-dyadic activation at `frac` (mag·2^-frac, alternating sign) — the
/// only inputs the boundary `cast_values` accepts.
fn exact_dyadic(n: usize, frac: u32, rng: &mut impl Rng) -> Vec<B> {
    let scale = crate::wide::pow2::<B>(-(frac as i32));
    (0..n)
        .map(|i| {
            let m: u64 = rng.gen_range(0..(1u64 << 16));
            let v = B::from(m) * scale;
            if i % 2 == 0 { v } else { -v }
        })
        .collect()
}

/// CORRECTNESS GATE (forward): the resident MLP block forward computes `out`
/// and every activation bit-exactly vs the independent CPU faithful reference,
/// its `out` claim VERIFIES with the ordinary verifier, and the RESIDENCY
/// LEDGER shows ONLY one-time weights (x + Wgate/Wup/Wdown + silu table) + the
/// eq-vectors + FS scalars cross — NO O(2ⁿ) activation (normed/gate/up/silu/h/
/// out) ever re-crosses the bus (D→H is EXACTLY the round-polys).
#[test]
fn mlp_block_forward_bitexact_verifies_and_resident() {
    let mut rng = test_rng();
    let frac = 8u32;
    // (r0, dm, df) small; df = "wide" dim, like the real MLP shape.
    for &(r0, dm, df) in &[(2usize, 3usize, 4usize), (3, 2, 3), (2, 4, 2)] {
        let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
        let x = exact_dyadic(rows * dmodel, frac, &mut rng);
        let wgate = rand_base(dmodel * dff, &mut rng);
        let wup = rand_base(dmodel * dff, &mut rng);
        let wdown = rand_base(dff * dmodel, &mut rng);
        let table_len = 37usize;
        let silu_table = rand_base(table_len, &mut rng);
        let rf = rand_base(rows, &mut rng);
        let eq_f = rand_ext(rows, &mut rng);
        let eq_g = rand_ext(rows, &mut rng);

        let o = resident_mlp_block_forward(
            &x, frac, &wgate, &wup, &wdown, &silu_table, &rf, &eq_f, &eq_g, r0, dm, df, b"mlp-fwd",
        );
        assert!(o.verified, "forward out claim must verify ({r0},{dm},{df})");

        let (out_r, xc_r, normed_r, gate_r, up_r, silu_r, h_r, perm_r) =
            mlp_forward_reference(&x, frac, &wgate, &wup, &wdown, &silu_table, &rf, r0, dm, df);
        assert_eq!(o.xc, xc_r, "xc (boundary cast) mismatch");
        assert_eq!(o.normed, normed_r, "normed (rmsnorm) mismatch");
        assert_eq!(o.gate, gate_r, "gate GEMM mismatch");
        assert_eq!(o.up, up_r, "up GEMM mismatch");
        assert_eq!(o.perm, perm_r, "silu gather perm mismatch");
        assert_eq!(o.silu, silu_r, "silu gather mismatch");
        assert_eq!(o.h, h_r, "hadamard h mismatch");
        assert_eq!(o.out, out_r, "block out mismatch");
        let s_ref = mlp_forward_claim_reference(
            &x, frac, &wgate, &wup, &wdown, &silu_table, &rf, &eq_f, &eq_g, r0, dm, df,
        );
        assert_eq!(o.rs.claimed_sum, s_ref, "out claimed sum != reference");

        // Residency ledger: D→H = only the dm round-polys.
        assert_eq!(o.ledger.d2h_bytes, dm * 3 * EXT_ELEM_BYTES, "D→H must be only round-polys");
        // H→D = x + Wgate + Wup + Wdown + silu_table (base) + eq_f + eq_g (rows
        // ext) + dm challenges. NO activation (cast/rmsnorm/gate/up/silu/h out)
        // crosses.
        let base_up =
            (rows * dmodel + dmodel * dff + dmodel * dff + dff * dmodel + table_len) * BASE_ELEM_BYTES;
        let expected_h2d = base_up + (2 * rows) * EXT_ELEM_BYTES + dm * EXT_ELEM_BYTES;
        assert_eq!(o.ledger.h2d_bytes, expected_h2d, "H→D = one-time weights + eq + challenges only");
    }
}

/// CORRECTNESS GATE (backward): the resident MLP block backward + SGD computes
/// grad_x, all three weight gradients, and the updated masters bit-exactly vs
/// the independent reference, its grad_x claim VERIFIES, and the RESIDENCY
/// LEDGER is clean — D→H is EXACTLY the round-polys (no grad/adjoint crosses),
/// H→D is EXACTLY the one-time uploads + eq + challenges.
#[test]
fn mlp_block_backward_bitexact_verifies_and_resident() {
    let mut rng = test_rng();
    let frac = 8u32;
    for &(r0, dm, df) in &[(2usize, 3usize, 4usize), (3, 2, 3), (2, 4, 2)] {
        let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
        let x = exact_dyadic(rows * dmodel, frac, &mut rng);
        let wgate = rand_base(dmodel * dff, &mut rng);
        let wup = rand_base(dmodel * dff, &mut rng);
        let wdown = rand_base(dff * dmodel, &mut rng);
        let silu_table = rand_base(37, &mut rng);
        let deriv_table = rand_base(41, &mut rng);
        let rf = rand_base(rows, &mut rng);
        let grad_out = rand_base(rows * dmodel, &mut rng);
        let eq_f = rand_ext(rows, &mut rng);
        let eq_g = rand_ext(rows, &mut rng);
        let lr = B::from(5u64);

        // Forward to obtain the saved acts (host views, no bus cost).
        let (_out, xc, normed, _gate, up, silu, _h, perm) =
            mlp_forward_reference(&x, frac, &wgate, &wup, &wdown, &silu_table, &rf, r0, dm, df);

        let o = resident_mlp_block_backward(
            &grad_out, &xc, &normed, &up, &silu, &perm, &rf, &wgate, &wup, &wdown, &deriv_table,
            &eq_f, &eq_g, r0, dm, df, lr, b"mlp-bwd",
        );
        assert!(o.verified, "backward grad_x claim must verify ({r0},{dm},{df})");

        let (gx_r, gwg_r, gwu_r, gwd_r, wg_r, wu_r, wd_r, claim_r) = mlp_backward_reference(
            &grad_out, &xc, &normed, &up, &silu, &perm, &rf, &wgate, &wup, &wdown, &deriv_table,
            &eq_f, &eq_g, r0, dm, df, lr,
        );
        assert_eq!(o.grad_x, gx_r, "grad_x mismatch");
        assert_eq!(o.grad_wgate, gwg_r, "grad_Wgate mismatch");
        assert_eq!(o.grad_wup, gwu_r, "grad_Wup mismatch");
        assert_eq!(o.grad_wdown, gwd_r, "grad_Wdown mismatch");
        assert_eq!(o.wgate_new, wg_r, "Wgate master update mismatch");
        assert_eq!(o.wup_new, wu_r, "Wup master update mismatch");
        assert_eq!(o.wdown_new, wd_r, "Wdown master update mismatch");
        assert_eq!(o.rs.claimed_sum, claim_r, "grad_x claimed sum != reference");

        // Residency ledger: D→H = only the dm round-polys.
        assert_eq!(o.ledger.d2h_bytes, dm * 3 * EXT_ELEM_BYTES, "D→H must be only round-polys");
        // H→D = grad_out + xc + normed + up + silu + Wgate + Wup + Wdown +
        // deriv_table (base) + eq_f + eq_g (rows ext) + dm challenges.
        let base_up = (rows * dmodel                 // grad_out
            + rows * dmodel                          // xc
            + rows * dmodel                          // normed
            + rows * dff                             // up
            + rows * dff                             // silu
            + dmodel * dff + dmodel * dff + dff * dmodel // Wgate/Wup/Wdown
            + deriv_table.len())                     // deriv table
            * BASE_ELEM_BYTES;
        let expected_h2d = base_up + (2 * rows) * EXT_ELEM_BYTES + dm * EXT_ELEM_BYTES;
        assert_eq!(o.ledger.h2d_bytes, expected_h2d, "H→D = one-time uploads + eq + challenges only");
    }
}

/// COMBINED GATE (the bench entry): forward + backward in one scope, both the
/// device-to-device (`resident=true`) and per-op round-trip (`resident=false`)
/// paths compute the identical `out`/`grad_x` bit-for-bit (vs the reference),
/// BOTH claims VERIFY on either path, and the ledger shows the residency win:
/// the resident path's D→H is ONLY the two sum-checks' round-polys and it moves
/// strictly less total than per-op.
#[test]
fn mlp_block_combined_bitexact_verifies_and_ledger_shows_residency() {
    let mut rng = test_rng();
    let frac = 8u32;
    for &(r0, dm, df) in &[(2usize, 3usize, 4usize), (3, 3, 2)] {
        let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
        let x = exact_dyadic(rows * dmodel, frac, &mut rng);
        let wgate = rand_base(dmodel * dff, &mut rng);
        let wup = rand_base(dmodel * dff, &mut rng);
        let wdown = rand_base(dff * dmodel, &mut rng);
        let silu_table = rand_base(37, &mut rng);
        let deriv_table = rand_base(41, &mut rng);
        let rf = rand_base(rows, &mut rng);
        let grad_out = rand_base(rows * dmodel, &mut rng);
        let eq_ff = rand_ext(rows, &mut rng);
        let eq_fg = rand_ext(rows, &mut rng);
        let eq_bf = rand_ext(rows, &mut rng);
        let eq_bg = rand_ext(rows, &mut rng);
        let lr = B::from(3u64);

        let res = resident_mlp_block(
            &x, frac, &wgate, &wup, &wdown, &silu_table, &deriv_table, &grad_out, &rf,
            &eq_ff, &eq_fg, &eq_bf, &eq_bg, r0, dm, df, lr, true, b"mlp-block",
        );
        let per = resident_mlp_block(
            &x, frac, &wgate, &wup, &wdown, &silu_table, &deriv_table, &grad_out, &rf,
            &eq_ff, &eq_fg, &eq_bf, &eq_bg, r0, dm, df, lr, false, b"mlp-block",
        );

        // Reference (forward acts → backward).
        let (out_r, xc, normed, _g, up, silu, _h, perm) =
            mlp_forward_reference(&x, frac, &wgate, &wup, &wdown, &silu_table, &rf, r0, dm, df);
        let fwd_claim_r = mlp_forward_claim_reference(
            &x, frac, &wgate, &wup, &wdown, &silu_table, &rf, &eq_ff, &eq_fg, r0, dm, df,
        );
        let (gx_r, .., bwd_claim_r) = mlp_backward_reference(
            &grad_out, &xc, &normed, &up, &silu, &perm, &rf, &wgate, &wup, &wdown, &deriv_table,
            &eq_bf, &eq_bg, r0, dm, df, lr,
        );

        for (tag, o) in [("resident", &res), ("per-op", &per)] {
            assert!(o.fwd_verified, "{tag}: forward claim must verify ({r0},{dm},{df})");
            assert!(o.bwd_verified, "{tag}: backward claim must verify ({r0},{dm},{df})");
            assert_eq!(o.out, out_r, "{tag}: out mismatch");
            assert_eq!(o.grad_x, gx_r, "{tag}: grad_x mismatch");
            assert_eq!(o.fwd_rs.claimed_sum, fwd_claim_r, "{tag}: forward claim != reference");
            assert_eq!(o.bwd_rs.claimed_sum, bwd_claim_r, "{tag}: backward claim != reference");
        }

        // Resident D→H = only the two sum-checks' round-polys (dm rounds each).
        assert_eq!(
            res.ledger.d2h_bytes,
            2 * dm * 3 * EXT_ELEM_BYTES,
            "resident D→H must be only the round-polys ({r0},{dm},{df})"
        );
        assert!(
            per.ledger.total_bytes() > res.ledger.total_bytes(),
            "resident must move strictly less than per-op ({r0},{dm},{df})"
        );
        let _ = dff;
    }
}

/// TAMPER GATE: a corrupted forward claim must be REJECTED — residency
/// preserves soundness on the whole MLP block, it doesn't just echo "accept".
#[test]
fn mlp_block_rejects_tampered_forward_claim() {
    let mut rng = test_rng();
    let (r0, dm, df) = (2usize, 3usize, 4usize);
    let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
    let frac = 8u32;
    let x = exact_dyadic(rows * dmodel, frac, &mut rng);
    let wgate = rand_base(dmodel * dff, &mut rng);
    let wup = rand_base(dmodel * dff, &mut rng);
    let wdown = rand_base(dff * dmodel, &mut rng);
    let silu_table = rand_base(37, &mut rng);
    let rf = rand_base(rows, &mut rng);
    let eq_f = rand_ext(rows, &mut rng);
    let eq_g = rand_ext(rows, &mut rng);

    let o = resident_mlp_block_forward(
        &x, frac, &wgate, &wup, &wdown, &silu_table, &rf, &eq_f, &eq_g, r0, dm, df, b"mlp-fwd",
    );
    let mut vt = Transcript::new(b"mlp-fwd");
    let tampered = o.rs.claimed_sum + E::from(1u64);
    let bad = verify_ext(tampered, dm, &o.rs.proof, &mut vt);
    assert!(
        bad.is_none() || bad.map(|(_, e)| e != o.rs.f_final * o.rs.g_final).unwrap_or(true),
        "tampered forward claim must not verify"
    );
}
