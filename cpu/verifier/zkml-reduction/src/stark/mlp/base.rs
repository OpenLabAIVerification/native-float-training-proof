//! **THE SiLU DERIVATION** — the public pointwise map a faithful-MLP lookup
//! table must implement, and the magnitude bound that makes its decode a
//! statement rather than a formality.
//!
//! FOURTH INSTANCE of TCB_SPLIT_MAP.md §8.3. Both hubs' only real blocker was a
//! public derivation (`canonical_attn_exp`, `public_onehot_eval`); the rsqrt
//! band was the third; this is the fourth. Three of
//! `stark::mlp::backward_ext`'s nine `verify_*` were blocked on exactly one
//! item, `faithful_silu_spec` — the reference SiLU the verifier recomputes so
//! the table it checks is DERIVED rather than READ.
//!
//! That matters beyond the call graph, and `archive:verifier-boundary` / §6.1 say
//! why: `LayerStatement::silu_table` is a prover-supplied array, and out of
//! process there is no caller to supply an independent one. A derivation on the
//! auditor's side is the only thing that can ever close that, so it belongs
//! here.
//!
//! `silu_ref` came with it. It is the DEFINITION — `x / (1 + e^-x)`, three
//! lines — and it was living in `llama_mixed`, a BN254-era module the deletion
//! pass of §8.4 is aimed at. A definition the auditor needs cannot sit inside a
//! deletion candidate.
//!
//! `FAITHFUL_SILU_MAG_BITS` moved as a `field_bound!` INVOCATION rather than as
//! a literal, for the reason §7.3 states: a bound with two definitions is not a
//! bound. Its four generated gates move with it from `zkml-proto`'s test binary
//! to this crate's, which the test census reconciles automatically (it counts
//! invocations under `zkml-proto/src` and adds four per invocation; one fewer
//! invocation, four fewer expected, four fewer listed).

use ark_ff::PrimeField;

/// `x / (1 + e^-x)`. THE DEFINITION of SiLU/swish, and the reference every
/// faithful-MLP table in the repo is checked against.
pub fn silu_ref(x: f64) -> f64 {
    crate::profile::hist("f64.exp", 0, 1);
    // `x / (1 + e^-x)`, algebraically rearranged so the exponential is ALWAYS of
    // a negative argument. `crate::dyadic::exp_neg` is libm-free (and therefore
    // bit-identical on every IEEE-754 platform) but only defined there, which is
    // what this branch buys: for `x < 0`, `e^-x = 1/t` and
    // `x/(1 + 1/t) = x·t/(t + 1)`.
    //
    // Why it matters that this is libm-free: `check_table_spec` compares
    // `outputs[j] == spec(inputs[j])` INSIDE a verifier, so a libm that rounded
    // one table entry differently would have refused an honest proof. Same bug
    // as `WideExpTables::matches_spec` had, same fix.
    //
    // The tails behave exactly as the old form did: `t = 0` past |x| = 45 gives
    // `x` for large positive `x` and `±0.0` for large negative `x`, where the
    // old form divided by an infinity.
    let t = crate::dyadic::exp_neg(x.abs());
    if x >= 0.0 {
        x / (1.0 + t)
    } else {
        x * t / (t + 1.0)
    }
}

// # It was 63, and 63 is DEAD CODE over Goldilocks
//
// The doc here used to say the cap "does bite over BN254" and call the
// Goldilocks vacuity harmless because `check_table_spec`'s equality carries the
// check. Both halves were true and neither is a reason to state a guard that
// does not exist: MEASURED over 50000 genuine field inverses, this spec and its
// two `_ext` twins reached `SPEC_OUT_OF_DOMAIN` **0** times over Goldilocks,
// against 50000/50000 over BN254 and 49957/50000 for the correctly-sized
// sibling `clean_act_spec` (cap 53) in the same family
// (`REDTEAM_SWEEP_TWINS.md` §T4).
//
// 53 is not "62 minus slack" — it is the ANALYTIC width. The spec's next line
// is `magnitude as f64`, which is exact only to 53 bits, so past that the
// "independent decode" would be a rounded one. It is the same value, chosen for
// the same reason, as `stark::mlp::backward_ext::CLEAN_GATE_MAG_BITS`. The domain
// statement it makes is `|x| < 2^32` at [`FAITHFUL_SILU_FRAC`] — far above any
// BF16 activation the gate buffer can hold, and now REACHABLE.
// Matching `stark::mlp::ext::faithful_silu_spec` deliberately: a table that
// passes one twin must pass the other.
crate::field_bound! {
    /// The faithful-SiLU table's magnitude cap. See the long note above: 53 is
    /// the ANALYTIC width (the spec's next line is `magnitude as f64`, exact only
    /// to 53 bits), not "62 minus slack". It is numerically
    /// `wide::MAX_EXACT_F64_MAGNITUDE_BITS`, restated here as a literal because
    /// `field_bound!` needs a `const` expression it can also feed to the
    /// generated gates; the equality is asserted immediately below so the two
    /// cannot drift.
    ///
    /// MEASURED (`REDTEAM_SWEEP_TWINS.md` T4): with the old vacuous 63, the two
    /// `_ext` twins reached `SPEC_OUT_OF_DOMAIN` 0/50000 times over Goldilocks
    /// against 49957/50000 for this correctly-sized sibling.
    name: faithful_silu_mag,
    bits: 53,
    fields: [crate::goldilocks::Goldilocks, ark_bn254::Fr],
    max_admitted_fraction: 1e-3,
    const_bits_ident: FAITHFUL_SILU_MAG_BITS,
    predicate_ident: faithful_silu_mag_admits,
    test_mod_ident: faithful_silu_mag_field_bound,
}
const _: () = assert!(FAITHFUL_SILU_MAG_BITS == crate::wide::MAX_EXACT_F64_MAGNITUDE_BITS);
// `< 64` PERMITTED THE VACUOUS 63 and is why T4 was not caught at build time.
const _: () = assert!(
    FAITHFUL_SILU_MAG_BITS <= crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND,
    "a magnitude budget above 62 cannot reject anything over Goldilocks"
);
const _: () = assert!(
    FAITHFUL_SILU_MAG_BITS <= crate::wide::MAX_EXACT_F64_MAGNITUDE_BITS,
    "the magnitude must round-trip exactly through f64"
);

/// The frac at which every BF16 stream value is an exact integer multiple of
/// `2^-FAITHFUL_SILU_FRAC`. The field-generic mirror of
/// [`crate::stark::mlp::ext::FAITHFUL_SILU_FRAC`]; `faithful_silu_spec_matches_the_ext_twin`
/// pins the two together so they cannot drift.
pub const FAITHFUL_SILU_FRAC: u32 = 21;

/// The PUBLIC pointwise SiLU map a BF16-stream lookup table on this spine must
/// implement: decode the exact dyadic the gate field element is, apply
/// `Bf16::quantize(silu_ref(·))`, re-embed.
///
/// Field-generic, because [`verify_mlp_spine_mixed`] is (Ligero/Goldilocks AND
/// Hyrax/BN254). Reached through an INDEPENDENT dyadic decode rather than by
/// calling any table constructor — a table compared against a reference built by
/// the code under test proves nothing.
///
/// STATED ASSUMPTION, the same one the ext twin carries: a field embedding of a
/// dyadic is only injective at a FIXED frac, so this is the right map exactly
/// when the input is the embedding of a flush-to-zero'd BF16 — which is what the
/// gate buffer holds, being the output of a BF16 cast whose claim the
/// surrounding chain binds. An input outside the domain gets a
/// nothing-up-my-sleeve constant, i.e. it is rejected.
pub fn faithful_silu_spec<F: PrimeField>(v: F) -> F {
    match crate::wide::decompose_exact_dyadic::<F>(v, FAITHFUL_SILU_FRAC, FAITHFUL_SILU_MAG_BITS) {
        Some((sign, magnitude)) => {
            // Exact in f64 at any width: a BF16 magnitude carries <= 8 significant bits.
            let x = (magnitude as f64) * 2f64.powi(-(FAITHFUL_SILU_FRAC as i32));
            let x = if sign { -x } else { x };
            crate::bf16::Bf16::quantize(silu_ref(x)).to_field::<F>()
        }
        None => F::from(0xDEAD_BEEF_DEAD_BEEFu64),
    }
}
#[cfg(test)]
mod libm_free_silu_tests;
