#![cfg(test)]
use super::*;
use crate::dyadic::Dyadic;
use crate::lookup::Table;
use crate::stark::attn::ext::check_table_spec;

/// GATE (A5 on the HOST faithful path): the SiLU table that ships with an
/// MLP-spine proof is now held to [`faithful_silu_spec`].
///
/// The honest table here is built the way every prover on this path builds
/// it (sorted-unique BF16 gate values → `Bf16::quantize(silu_ref(·))`), from
/// BF16 values written out in THIS test — NOT by calling `forward` or any
/// other table constructor, and the spec reaches the same map through an
/// independent dyadic decode. The forged tables are the executed A5 shapes:
/// a constant output, an all-zero output, and a duplicated input row (a
/// "table" that is not a function).
#[test]
fn faithful_silu_spec_binds_the_mlp_table() {
    use ark_ff::PrimeField as _;
    let vals: Vec<Bf16> = [-4.0f64, -1.5, -0.5, 0.0, 0.25, 1.0, 2.5, 7.0, 33.0]
        .iter()
        .map(|&x| Bf16::quantize(x))
        .collect();
    let mut order: Vec<usize> = (0..vals.len()).collect();
    order.sort_by(|&a, &b| {
        vals[a].to_field::<B>().into_bigint().cmp(&vals[b].to_field::<B>().into_bigint())
    });
    let inputs: Vec<B> = order.iter().map(|&i| vals[i].to_field::<B>()).collect();
    let outputs: Vec<B> = order
        .iter()
        .map(|&i| Bf16::quantize(crate::stark::mlp::base::silu_ref(vals[i].dequantize())).to_field::<B>())
        .collect();
    let honest = Table { inputs: inputs.clone(), outputs };
    assert!(check_table_spec(&honest, &faithful_silu_spec), "the honest SiLU table must pass");

    let const42 = Table { inputs: inputs.clone(), outputs: vec![B::from(42u64); inputs.len()] };
    assert!(!check_table_spec(&const42, &faithful_silu_spec), "a constant 'SiLU' must reject");

    let zeroed = Table { inputs: inputs.clone(), outputs: vec![B::zero(); inputs.len()] };
    assert!(!check_table_spec(&zeroed, &faithful_silu_spec), "an all-zero 'SiLU' must reject");

    let mut dup = honest.clone();
    dup.inputs[1] = dup.inputs[0];
    assert!(!check_table_spec(&dup, &faithful_silu_spec), "a duplicated input row must reject");

    // One output nudged — the pointwise compare, not just the shape.
    let mut nudged = honest.clone();
    nudged.outputs[3] += B::from(1u64);
    assert!(!check_table_spec(&nudged, &faithful_silu_spec), "a single wrong output must reject");
}

/// THE JOINT FIX, LANDED. This test used to be
/// `the_faithful_silu_domain_bound_cannot_reject_over_goldilocks`: it asserted
/// the DEFECT on purpose, because at `FAITHFUL_SILU_MAG_BITS = 63` the decode's
/// `None` arm was unreachable over Goldilocks and the fix could not go in one
/// twin at a time (`stark::mlp::base::tests::faithful_silu_spec_matches_the_ext_twin`
/// compares the two specs pattern-for-pattern). Both twins moved together —
/// `stark::mlp::ext::FAITHFUL_SILU_MAG_BITS` is now a re-export of
/// `stark::mlp::base::FAITHFUL_SILU_MAG_BITS` — so the assertion that was written out
/// in a comment below the old body is now the body.
///
/// `stark::mlp::base::tests::the_faithful_table_domain_guard_is_reachable_in_every_twin`
/// is the population-scale version (four twins × 20000 field inverses); this is
/// the single deterministic witness at the boundary the old budget straddled.
#[test]
fn the_faithful_silu_domain_bound_rejects_over_goldilocks() {
    // 2^62 — inside the budget the bound USED to have (63, vacuous over
    // Goldilocks: `decompose_exact_dyadic` returns the centered representative,
    // which is `< 2^63` by construction), outside the one it has now.
    let mag = 1u64 << crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND;
    let v = crate::wide::fixed_point_to_field::<B>(false, mag, FAITHFUL_SILU_FRAC);
    assert!(
        crate::wide::decompose_exact_dyadic::<B>(v, FAITHFUL_SILU_FRAC, 63).is_some(),
        "63 must still be shown UNABLE to reject a 2^62 magnitude — that is the vacuity \
         this constant used to carry, and the reason the tripwire is `<= 62` not `< 64`"
    );
    assert!(
        crate::wide::decompose_exact_dyadic::<B>(v, FAITHFUL_SILU_FRAC, FAITHFUL_SILU_MAG_BITS)
            .is_none(),
        "the landed budget must refuse it"
    );
    assert_eq!(
        faithful_silu_spec(v),
        B::from(0xDEAD_BEEF_DEAD_BEEFu64),
        "an out-of-domain magnitude must reach SPEC_OUT_OF_DOMAIN, not be silently decoded"
    );
    // …and the constant itself must be one the FIELD can act on.
    assert!(crate::wide::magnitude_bound_is_effective::<B>(FAITHFUL_SILU_MAG_BITS));
    assert!(!crate::wide::magnitude_bound_is_effective::<B>(63), "63 is the defect's value");
}

/// The spec's DOMAIN claim: over every BF16 value this stream can carry, the
/// dyadic decode is injective and agrees with the direct construction — so
/// turning the check on cannot reject an honest prover.
#[test]
fn faithful_silu_spec_agrees_over_the_stream_range() {
    let mut seen = std::collections::HashMap::new();
    let mut n = 0usize;
    for bits in 0..(1u32 << 16) {
        let q = <Bf16 as Dyadic>::from_bits(bits);
        // The stream's alphabet: flush-to-zero'd values only. A raw subnormal
        // bit pattern (k far below -21) is not a value any BF16 cast in this
        // repo emits, and it is outside the spec's declared domain — see
        // `FAITHFUL_SILU_FRAC`.
        if q != q.ftz() {
            continue;
        }
        let x = q.dequantize();
        // The declared domain follows the cap: `FAITHFUL_SILU_MAG_BITS` is
        // now 53 (the f64-exact width), so the spec states `|x| < 2^32` at
        // `FAITHFUL_SILU_FRAC = 21`. It was 63/`|x| < 2^42`, and 63 could not
        // reject anything over Goldilocks — see T4.
        if !(x.abs() < 2f64.powi(30)) {
            continue;
        }
        let v = q.to_field::<B>();
        let want = Bf16::quantize(crate::stark::mlp::base::silu_ref(x)).to_field::<B>();
        assert_eq!(faithful_silu_spec(v), want, "spec disagrees at {x}");
        if let Some(prev) = seen.insert(v, want) {
            assert_eq!(prev, want, "two in-domain BF16 values alias to one field element");
        }
        n += 1;
    }
    assert!(n > 10_000, "the sweep must cover the stream range (covered {n})");
}
