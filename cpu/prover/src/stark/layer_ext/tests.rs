#![cfg(test)]
use super::*;

/// `scaled_frac` fixes the SPEC the layer's softmax lookup table is held to,
/// so the scale it picks must be a property of the whole score vector, not of
/// the order it was traversed in. This is the sibling of M0_REVIEW claim 6's
/// frac-search fix with the WORST exposure in the repo: at
/// `ATTN_EXP_MAG_BITS = 54` a probe accepts an arbitrary field element with
/// probability ≈ 2^-9, and `ATTN_EXP_MAG_BITS + ATTN_EXP_MAX_FRAC = 102 ≫ 62`
/// means the uniqueness argument that protects the `field_finest_frac` twins
/// does not hold here at all. Only the `.all()` conjunction does.
#[test]
fn scaled_frac_is_a_full_vector_conjunction() {
    let inv = |n: u64| B::from(1u64) / B::from(n);
    let v = vec![B::from(4u64), -B::from(3u64) * inv(8), B::from(1u64) * inv(2), B::from(0u64)];
    let f = scaled_frac(&v).expect("a common scale exists");
    assert_eq!(f, 3, "3/8 forces frac 3");
    for &x in &v {
        assert!(
            crate::wide::decompose_exact_dyadic::<B>(x, f, ATTN_EXP_MAG_BITS).is_some(),
            "the accepted scale must decode EVERY score, not just the one that set it"
        );
    }
    let mut rev = v.clone();
    rev.reverse();
    assert_eq!(scaled_frac(&rev), Some(f), "the scale is a function of the values, not their order");

    // THE ORDER-DEPENDENCE THIS REPLACED, on the fixture `stark::attn::base`'s
    // anti-drift gate uses: a small-mantissa dyadic `m·2^-k` has canonical
    // representative ≈ `m·p/2^k`, which slips under the 54-bit cap for small
    // `m` — so the old form skipped the leading `-3`s at `best = 0`, let
    // `900·2^-13` set frac 11 (900 = 4·225 is exact there), and returned a
    // scale at which the skipped scores no longer decode. The conjunction
    // form must return the real scale, 13.
    let ints: [i64; 8] = [-3, -3, -3, -3, 2, 2, 900, -900];
    let scores: Vec<B> = ints
        .iter()
        .map(|&m| {
            let v = if m >= 0 { B::from(m as u64) } else { -B::from((-m) as u64) };
            v * crate::wide::pow2::<B>(-13)
        })
        .collect();
    assert_eq!(scaled_frac(&scores), Some(13), "the conjunction must recover the scores' real scale");
    assert!(canonical_attn_exp(&scores).is_some(), "…so the exponential is defined for them");

    // Fail-closed: no common scale within the cap ⇒ None (the caller declines
    // to prove) rather than a silently coarse scale. NOTE the conjunction is
    // only as strong as the vector is long: at `ATTN_EXP_MAG_BITS = 54` a
    // SINGLE arbitrary element passes some probe with probability ~2^-9, so a
    // one-element vector gets no protection from it at all — which is why the
    // cap, not just the form, is on the shared-item list.
    let junk: Vec<B> = (1..=8u64).map(|k| inv(3) * B::from(k)).collect();
    assert_eq!(scaled_frac(&junk), None, "non-dyadic scores have no common scale");
}
