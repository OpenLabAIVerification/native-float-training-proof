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

/// GATE (Stage 3 headline): the whole per-token resident block VERIFIES with
/// the ordinary verifier, its claimed sum matches the independent reference,
/// and — the invariant — the ONLY bus traffic is Fiat–Shamir scalars + the
/// one-time weight uploads. Specifically D→H is EXACTLY the round-polynomials
/// (no witness/operand ever comes back) and H→D is EXACTLY the weights + the
/// small eq-vectors + the per-round challenges (no O(2ⁿ) buffer re-uploaded).
#[test]
fn resident_block_verifies_and_only_scalars_cross() {
    let mut rng = test_rng();
    for &(arv, acv, bcv) in &[(3usize, 4usize, 4usize), (4, 3, 5), (5, 2, 3)] {
        let (rows, cols) = (1usize << arv, 1usize << bcv);
        let a = rand_base((1 << arv) * (1 << acv), &mut rng);
        let b = rand_base((1 << acv) * (1 << bcv), &mut rng);
        let eq_f = rand_ext(rows, &mut rng);
        let eq_g = rand_ext(rows, &mut rng);

        let out = resident_block(&a, &b, &eq_f, &eq_g, arv, acv, bcv, b"resident-block");
        assert!(out.verified, "resident block must verify ({arv},{acv},{bcv})");

        let s_ref = resident_block_reference(&a, &b, &eq_f, &eq_g, arv, acv, bcv);
        assert_eq!(out.rs.claimed_sum, s_ref, "claimed sum != reference ({arv},{acv},{bcv})");

        // D→H: only the bcv round-polynomials (3 GF(p²) each). NOTHING else
        // comes back — no witness tensor, no restricted operand.
        assert_eq!(
            out.ledger.d2h_bytes,
            bcv * 3 * EXT_ELEM_BYTES,
            "D→H must be exactly the round-polys ({arv},{acv},{bcv})"
        );
        // H→D: one-time weights (|a|+|b| base) + eq_f + eq_g (rows ext each) +
        // bcv challenges (1 ext each). No O(2ⁿ) buffer is re-uploaded.
        let a_len = (1usize << arv) * (1usize << acv);
        let b_len = (1usize << acv) * (1usize << bcv);
        let expected_h2d =
            (a_len + b_len) * BASE_ELEM_BYTES + (2 * rows) * EXT_ELEM_BYTES + bcv * EXT_ELEM_BYTES;
        assert_eq!(out.ledger.h2d_bytes, expected_h2d, "H→D must be weights+eq+challenges only");
        let _ = cols;
    }
}

/// GATE (degenerate sizes): the resident chain must handle the edge sum-check
/// sizes the real prover hits — `cols=1` (0-variable sum-check, `prove_ext`'s
/// no-rounds path, e.g. a single-row contraction S=1) and `cols=2` (1 round).
/// Both must VERIFY and, at `cols=1`, cross ZERO round-poly bytes D→H.
#[test]
fn resident_block_degenerate_sizes() {
    let mut rng = test_rng();
    for &(arv, acv, bcv) in &[(4usize, 3usize, 0usize), (3, 4, 1), (0, 3, 3)] {
        let (rows, cols) = (1usize << arv, 1usize << bcv);
        let a = rand_base((1 << arv) * (1 << acv), &mut rng);
        let b = rand_base((1 << acv) * (1 << bcv), &mut rng);
        let eq_f = rand_ext(rows, &mut rng);
        let eq_g = rand_ext(rows, &mut rng);

        let out = resident_block(&a, &b, &eq_f, &eq_g, arv, acv, bcv, b"resident-block");
        assert!(out.verified, "degenerate block must verify ({arv},{acv},{bcv})");
        let s_ref = resident_block_reference(&a, &b, &eq_f, &eq_g, arv, acv, bcv);
        assert_eq!(out.rs.claimed_sum, s_ref, "degenerate claimed sum != reference");
        assert_eq!(out.ledger.d2h_bytes, bcv * 3 * EXT_ELEM_BYTES, "D→H must be exactly bcv round-polys");
        let _ = cols;
    }
}

/// GATE (tamper): a corrupted claimed sum must be REJECTED by the ordinary
/// verifier — the residency model preserves soundness, it doesn't just echo
/// "accept".
#[test]
fn resident_block_rejects_tampered_sum() {
    let mut rng = test_rng();
    let (arv, acv, bcv) = (4usize, 3usize, 5usize);
    let a = rand_base((1 << arv) * (1 << acv), &mut rng);
    let b = rand_base((1 << acv) * (1 << bcv), &mut rng);
    let eq_f = rand_ext(1 << arv, &mut rng);
    let eq_g = rand_ext(1 << arv, &mut rng);

    let out = resident_block(&a, &b, &eq_f, &eq_g, arv, acv, bcv, b"resident-block");
    // Re-verify with a tampered claimed sum: the first round-poly check
    // (rp[0]+rp[1] == claimed) must fail.
    let mut vt = Transcript::new(b"resident-block");
    let tampered = out.rs.claimed_sum + E::from(1u64);
    let bad = verify_ext(tampered, bcv, &out.rs.proof, &mut vt);
    assert!(
        bad.is_none() || bad.map(|(_, e)| e != out.rs.f_final * out.rs.g_final).unwrap_or(true),
        "tampered claimed sum must not verify"
    );
}

/// GATE (multi-layer residency): a two-layer chain `a→c1→c2` VERIFIES and the
/// intermediate activation `c1` never leaves the device — the ledger shows
/// H→D is EXACTLY the one-time weights (a, W1, W2) + eq + challenges, and D→H
/// is EXACTLY the round-polys. This is the whole-model per-token residency
/// invariant: activations chain layer-to-layer on-device, only scalars cross.
#[test]
fn resident_two_layer_verifies_and_activations_stay_resident() {
    let mut rng = test_rng();
    for &(r0, k0, k1, k2) in &[(3usize, 4usize, 3usize, 4usize), (4, 2, 5, 3)] {
        let rows = 1usize << r0;
        let a = rand_base((1 << r0) * (1 << k0), &mut rng);
        let w1 = rand_base((1 << k0) * (1 << k1), &mut rng);
        let w2 = rand_base((1 << k1) * (1 << k2), &mut rng);
        let eq_f = rand_ext(rows, &mut rng);
        let eq_g = rand_ext(rows, &mut rng);

        let out = resident_two_layer(&a, &w1, &w2, &eq_f, &eq_g, r0, k0, k1, k2, b"resident-2layer");
        assert!(out.verified, "two-layer chain must verify ({r0},{k0},{k1},{k2})");
        let s_ref = resident_two_layer_reference(&a, &w1, &w2, &eq_f, &eq_g, r0, k0, k1, k2);
        assert_eq!(out.rs.claimed_sum, s_ref, "two-layer claimed sum != reference");

        assert_eq!(out.ledger.d2h_bytes, k2 * 3 * EXT_ELEM_BYTES, "D→H must be only round-polys");
        let a_len = (1usize << r0) * (1usize << k0);
        let w1_len = (1usize << k0) * (1usize << k1);
        let w2_len = (1usize << k1) * (1usize << k2);
        let expected_h2d =
            (a_len + w1_len + w2_len) * BASE_ELEM_BYTES + (2 * rows) * EXT_ELEM_BYTES + k2 * EXT_ELEM_BYTES;
        assert_eq!(
            out.ledger.h2d_bytes, expected_h2d,
            "H→D must be one-time weights+eq+challenges only (c1/c2 never cross)"
        );
    }
}

/// GATE (Stage-2-in-the-chain): the layer-boundary cast is a resident
/// device-to-device op (no bus traffic) and is bit-exact with the production
/// `cast_values` (now integer, Stage 2). Inputs are exact dyadics at the
/// declared frac so the cast is well-defined.
#[test]
fn resident_cast_is_device_to_device_and_bitexact() {
    let frac = 16u32;
    let scale = crate::wide::pow2::<B>(-(frac as i32));
    // A spread of exact-dyadic values (both signs), incl. the fp8 subnormal
    // range and normal range at this frac.
    let mags: [u64; 8] = [1, 3, 30, 127, 300, 1024, 4096, 60000];
    let c: Vec<B> = mags
        .iter()
        .enumerate()
        .map(|(i, &m)| {
            let v = B::from(m) * scale;
            if i % 2 == 0 { v } else { -v }
        })
        .collect();

    let mut p = GpuPipeline::new();
    let c_dev = p.upload_base(&c);
    let before = p.ledger().total_bytes();
    let (reembed_dev, q) = p.cast_resident::<Fp8>(&c_dev, frac);
    let after = p.ledger().total_bytes();

    assert_eq!(after, before, "cast_resident must be device-to-device (no bus traffic)");

    let q_ref = crate::cast::cast_values::<B, Fp8>(&c, frac);
    assert_eq!(q, q_ref, "resident cast != production cast_values");
    let reembed_ref: Vec<B> = q_ref.iter().map(|v| v.to_field::<B>()).collect();
    assert_eq!(reembed_dev.host_view(), &reembed_ref[..], "re-embedded operand mismatch");
}
