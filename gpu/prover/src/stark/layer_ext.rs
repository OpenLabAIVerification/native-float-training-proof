//! STARK bet: the CANONICAL SOFTMAX EXPONENTIAL SPEC, and the fixed-point scale
//! its lookup table is stated over.
//!
//! # What this module is, and what it used to be
//!
//! It used to also carry a whole `_ext` decode LAYER — an MLP residual block, an
//! MLP half, an attention half, an unnormalized attention inner, and a layer
//! composition over them, each with its own prove/verify pair. That composition
//! was superseded by the RESIDENT family (`resident::mlp::sound`,
//! `resident::attn::sound`, `resident::layer_sound`, `resident::model::sound`), which
//! is what production runs, and by 2026-08 the `_ext` copy had ZERO callers
//! outside its own test module: a test-only ISLAND duplicating a live argument,
//! and one of the four parallel families that make the "fix one, grep for
//! siblings" defect class possible. It was deleted in step 3b of the verifier
//! consolidation; that commit carries the test-by-test accounting of where each
//! deleted gate's coverage now lives.
//!
//! What survives is the part nothing else defines:
//!
//!   * [`canonical_attn_exp`] / [`canonical_attn_exp_ints`] /
//!     [`canonical_attn_exp_table`] — the verifier's RECOMPUTATION of the
//!     exponential (public digit tables, max-shifted,
//!     [`ATTN_EXP_OUT_FRAC_BITS`]) from a scaled-score vector. This is the SPEC a
//!     softmax lookup table is held to. Without it the table is trusted, and a
//!     prover hands over any table it likes while every downstream check —
//!     including the `Sum exp` normalizer binding — still passes, because they
//!     are all consistent with whatever table it is.
//!   * [`scaled_frac`] — the fixed-point scale that spec is stated at, as a
//!     FULL-VECTOR conjunction. At `ATTN_EXP_MAG_BITS = 54` a per-element probe
//!     accepts an arbitrary field element with probability about 2^-9, and
//!     `ATTN_EXP_MAG_BITS + ATTN_EXP_MAX_FRAC = 102 >> 62` means the uniqueness
//!     argument that protects the `field_finest_frac` twins does not hold here at
//!     all. Only the `.all()` conjunction does.
//!   * [`bf16_vec_frac`] — the bf16 vector frac helper, used across the repo.
//!
//! `stark::wide_exp_ext` / `resident::attn::sound` is the sound-by-design
//! construction production proves against; this module is the independent
//! reference the two are checked to agree with
//! (`stark::attn::base::tests::attn_exp_matches_stark_layer_ext`).

use crate::bf16::Bf16;
use crate::goldilocks::Goldilocks;
use crate::lookup::Table;

// **MOVED to `zkml_reduction::stark::layer_ext`** — the CANONICAL exponential and
// its bounds (TCB_SPLIT_MAP.md §5.2 step 5). `stark::attn::ext::
// verify_softmax_chained_ext` recomputes the softmax table from these rather
// than reading it off the proof, so the derivation is auditor-side code; it was
// that verifier's only remaining out-edge. Re-exported under the old paths.
pub use zkml_reduction::stark::layer_ext::{
    canonical_attn_exp, canonical_attn_exp_ints, scaled_frac, ATTN_EXP_DIGIT_BITS,
    ATTN_EXP_MAG_BITS, ATTN_EXP_MAX_DELTA_BITS, ATTN_EXP_MAX_FRAC, ATTN_EXP_NUM_DIGITS,
    ATTN_EXP_OUT_FRAC_BITS,
};

type B = Goldilocks;

/// The frac at which every element of a bf16 buffer is an exact dyadic — the
/// **REALIZED** one ([`crate::scale::realized_frac`]), not the format's
/// ([`crate::scale::quantized_frac`]).
///
/// # Why realized, which is a fix and not a rename
///
/// This used to read the frac straight off `Bf16::dyadic()`, whose mantissa is
/// the format's UNREDUCED 8-bit field: `1.0` comes back as `128·2^-7` and scored
/// 7. That is the right answer to "what grid is this alphabet on" — the question
/// a cast's target format asks — and this helper's doc said it existed for
/// exactly that, for a residual cast's frac. But every remaining caller (five,
/// exhaustively: `stark::attn::faithful_ext`, `stark::mlp::faithful_ext`,
/// `stark::model::faithful_ext` ×2, `stark::attn::decode_ext`,
/// `stark::model::decode_ext`) feeds it to `RmsNormParams::in_frac`, and that
/// consumer wants the other question answered: `2·in_frac + n_col` is the scale
/// its integer mean-square is DECODED at, so an over-declared `in_frac` buys
/// nothing and spends two mean-square magnitude bits per bit of slop — toward
/// the field wraparound clause (2a) exists to refuse. The rule is written out at
/// `resident::model::sound::revealed_realized_frac`, and the resident twins
/// (`resident::model::train_sound::activation_frac`) have always done it this way.
/// This is the host family's copy of that fix.
///
/// It does not, on its own, get real Llama-3.2-1B's token embedding under the
/// budget — that buffer realizes 21 against a ceiling of 19 — but it is the
/// difference between a site that is 2 bits over and one that is up to 9 over.
/// `ZKML_FRAC_PROBE=1` traces every call in order, which is the instrument this
/// wall did not have: clause (2a)'s panic names the rsqrt certificate and the
/// arithmetic it refused, never WHICH RMSNorm site asked. The published
/// diagnosis of the eleven-day `stark_train_model_bench` outage blamed the head
/// norm on exactly that evidence, and the site was layer 0's.
pub(crate) fn bf16_vec_frac(v: &[Bf16]) -> u32 {
    let f = crate::scale::realized_frac(v).get();
    if crate::runtime::flag("ZKML_FRAC_PROBE") {
        eprintln!("[FRAC] rmsnorm site: realized {f} (quantized {}, n={})",
            crate::scale::quantized_frac(v).get(), v.len());
    }
    f
}

// ---------------------------------------------------------------------------
// THE HOST `_ext` FAMILY'S VALIDATION PREAMBLE
//
// Red team round 11 enumerated every verify-side struct in the repository and
// found that the eight remaining "handed in by the prover and checked by
// nothing" field families were not eight independent defects:
//
//   > The class isn't per-field: the resident family has a validation preamble
//   > and the host `_ext` family has none. All 8 remaining class-(d) families
//   > are downstream of that.
//
// The resident preamble is `resident::model::sound::validate_exponent_rows`
// (with `resident::attn::sound::public_params_match_specs` and
// `resident::model::train_sound::validate_train_exponents_parts`). It runs BEFORE
// any sub-proof replays and re-derives the whole exponent chain by EQUALITY:
// every declared frac is recomputed from the statement's `x0_frac` plus the
// FORMAT of the cast reveals the proof itself carries, and a mismatch is a
// refusal. The host `_ext` family had nothing — `verify_faithful_model_ext`
// went from an arity check straight into the first sub-proof, filling every
// public parameter out of `layer.attn_wit` / `layer.mlp_wit`, i.e. out of the
// prover's own witness.
//
// WHY THE TWO FAMILIES DIVERGED, since that decides whether a port is even the
// right shape. The resident family was BUILT around a separate declared
// statement (`DeclaredLayerFracs`, `RowScales`, `LayerLeafFracs`) that the
// prover fills and the validator adjudicates, because the resident prover
// streams and the reduction cannot recompute a buffer it has already dropped.
// Having a declared object forced someone to ask what pins each field, and
// `validate_exponent_rows` is the answer. The host `_ext` family grew the other
// way: its verify params are STRUCTS BORROWED FROM THE WITNESS, so no field was
// ever written down as a declaration and nobody was ever forced to ask. The
// port is therefore not a copy of `validate_exponent_rows` — the host family
// has no `DeclaredLayerFracs` to walk — but of its two mechanisms:
//
//   (1) rows a half can pay LOCALLY, from public scalars it already holds
//       ([`norm_rows_ok`], [`projection_fracs_ok`]). These go inside the half
//       verifiers so every caller inherits them, which is the shape round 11's
//       own `eps_magnitude` fix took: one guard in the shared primitive rather
//       than fifteen chances to miss one.
//   (2) the CHAIN row, which needs the producing buffer's own reveal
//       ([`revealed_in_frac`]). Only a whole-model verifier holds both ends, so
//       that one is a preamble at the model entry point
//       (`stark::model::faithful_ext::validate_exponent_chain`).
//
// NONE OF THESE ABSORB. They are comparisons between values the transcript
// already carries, so the Fiat–Shamir image is byte-identical and no stored
// fingerprint rebaselines.
// ---------------------------------------------------------------------------

/// The REALIZED frac of a cast reveal's revealed targets — the host `CastProof`
/// twin of `resident::model::sound::revealed_realized_frac`, floored at 1 to match
/// the forward's own `bf16_vec_frac(..).max(1)`.
///
/// This is the value every host RMSNorm's `in_frac` IS: the forward reads it off
/// the buffer it is about to normalize, and that buffer is exactly the set of
/// targets the producing cast revealed. The reveal is TOTAL
/// (`cast::verify_chained_multi_ext` pins `revealed.len() == 1 << n_vars` before
/// absorbing anything) and its targets are tied to the out-claim, so this is a
/// pure derivation with nothing left for the prover to choose.
///
/// # REALIZED, not the alphabet's — and this row is the fifth site of that fix
///
/// It first shipped as `scale::quantized_frac`, which was wrong for the same
/// reason `f92e39f` (landed on the base while this branch was in flight) found
/// the five FORWARD sites wrong: `Bf16::dyadic()` returns the format's UNREDUCED
/// 8-bit mantissa, so `1.0` comes back as `128·2^-7` and scores 7. That is the
/// ALPHABET's grid, which is the right answer for a cast's target FORMAT and the
/// wrong one for `2·in_frac + n_col`, the scale an RMSNorm's integer mean-square
/// is DECODED at. The two differ by exactly the trailing zeros the data carries,
/// and on the real checkpoint that was 20–21 (over budget at every site) against
/// 17–19. A chain row deriving the alphabet's frac would have refused every
/// honest proof on the merged base.
///
/// Computed WITHOUT materializing the targets: at the head tie's real width the
/// same materialization cost 2 GiB of transient (see
/// `cast::verify_chained_multi_ext`'s note), and this runs on every cast in the
/// model. Otherwise it is `scale::realized_frac`, element for element.
pub fn revealed_in_frac<T: crate::dyadic::Dyadic>(p: &crate::cast::CastProof<B, T>) -> u32 {
    p.revealed
        .iter()
        .map(|(_, _, t)| {
            let (_, m, k) = t.dyadic();
            if m == 0 {
                return 0;
            }
            // Reduce to the odd mantissa: the value is unchanged, the exponent
            // rises by the mantissa's trailing zeros.
            let e = k + m.trailing_zeros() as i32;
            if e < 0 {
                (-e) as u32
            } else {
                0
            }
        })
        .max()
        .unwrap_or(0)
        .max(1)
}

/// THE PROJECTION ROW: an fp8 GEMM's wide output frac is
/// `FP8_PRODUCT_FRAC_BITS + s_a + s_w`, a pure function of two public scalars
/// the verify struct already carries — the operand cast's scale (pinned by
/// `cast::verify_rescale_chained_ext_at_scale`) and the weight's declared
/// per-tensor scale (which travels bundled with its commitment as one
/// model-identity object).
///
/// It is the CHECKED form of `scale::fp8_wide_frac`, which asserts on a negative
/// sum because every prover-side caller derives its scales from its own witness.
/// A verifier reached from proof metadata must refuse, not panic: "a malformed
/// file is a REFUSAL, not a crash" (round 11 §4/§5).
pub fn projection_frac_ok(declared: u32, s_a: i32, s_w: i32) -> bool {
    let f = crate::attention::FP8_PRODUCT_FRAC_BITS as i32 + s_a + s_w;
    f >= 0 && declared == f as u32
}

/// [`projection_frac_ok`] over a per-head/per-group vector. `s_w` is indexed
/// because the training family carries a scale PER HEAD while the fused
/// inference family shares one across a weight type.
pub fn projection_fracs_ok(declared: &[u32], s_a: i32, s_w: impl Fn(usize) -> i32) -> bool {
    declared.iter().enumerate().all(|(i, &f)| projection_frac_ok(f, s_a, s_w(i)))
}

/// THE NORM ROWS of one half.
///
/// * `n_col` — the RMSNorm's own column count is the model width. Already
///   pinned by the `y_claim` arity inside `verify_rmsnorm_matrix_chained_ext`;
///   stated here too because it costs nothing and this is the preamble.
/// * `frac_wide` — the frac of `x·r`, which is exactly `in_frac + r_frac`
///   because both factors are exact dyadics. Stating it pins `r_frac` to the
///   chain once `in_frac` is pinned: `r_frac` was class (b), argued from
///   `check_rsqrt_approx`'s clause (4), and is now derived here as well.
/// * `in_frac` — THE LIVE ONE, and the only row that needs a value from
///   outside: the frac of the producing buffer, via [`revealed_in_frac`]. With
///   it free a prover picks an `in_frac` at which the TRUE, sum-check-bound
///   `sum_sq` decodes to a field-wraparound ALIAS and `check_rsqrt_approx`
///   certifies an `r` for the alias — MEASURED at 3046x on the resident path
///   before `validate_exponent_rows` closed it there. `None` where the caller
///   is a half verifier that does not hold the producer (it still pays the two
///   local rows).
pub fn norm_rows_ok(
    rms: &crate::stark::norm::RmsNormParams,
    frac_wide: u32,
    n_model_vars: usize,
    in_frac: Option<u32>,
) -> bool {
    rms.n_col == n_model_vars
        && frac_wide.checked_sub(rms.r_frac) == Some(rms.in_frac)
        && in_frac.is_none_or(|f| rms.in_frac == f)
}


// ---------------------------------------------------------------------------
// The CANONICAL exponential: a public, deterministic function of the (masked)
// scaled scores alone, so the softmax lookup table is DERIVED rather than
// chosen. Prover and verifier call the very same function — the prover to build
// the table it ships, the verifier to recompute it from the table's own inputs
// (which the chained lookup pins to the scaled scores).
//
// Semantics = the deployed softmax's: `exp(scaled - max)` at fixed point, via
// the public digit tables (`WideExpTables::exp_fixed_from_digits`, the same
// integer rescale chain `wide_exp`/`resident::attn::sound` use). The max shift is
// what keeps it in range; it cancels in `attn = Σexp·V·Wo / Σexp`, which is why
// an arbitrary-but-fixed output scale is sound.
// ---------------------------------------------------------------------------





/// The softmax lookup table a layer prover must ship for a given (masked)
/// scaled-score vector: the deduped inputs with their CANONICAL exp outputs.
/// Also returns the per-key exp vector (the `exp_mat` witness) and `Σexp` (the
/// requant denominator), so a witness builder cannot accidentally derive them
/// from anything else.
pub fn canonical_attn_exp_table(scaled: &[B]) -> Option<(Table<B>, Vec<u64>, u128)> {
    use ark_ff::PrimeField as _;
    let exp = canonical_attn_exp_ints(scaled)?;
    let mut order: Vec<usize> = (0..scaled.len()).collect();
    order.sort_by(|&a, &b| scaled[a].into_bigint().cmp(&scaled[b].into_bigint()));
    let (mut inputs, mut outputs) = (Vec::<B>::new(), Vec::<B>::new());
    for &i in &order {
        if inputs.last() != Some(&scaled[i]) {
            inputs.push(scaled[i]);
            outputs.push(B::from(exp[i]));
        }
    }
    let sum = exp.iter().map(|&e| e as u128).sum();
    Some((Table { inputs, outputs }, exp, sum))
}

// ---------------------------------------------------------------------------
// Increment 3b: the full attention half, reducing x2 → x. Stitches:
//   x2 = x + attn_fixed  [residual split, reveal attn_fixed]
//   attn_fixed = round(U/Σexp) at in_frac   [division-requant, crux]
//   U = av·Wo             [Wo matmul, opens Wo]
//   av = exp·V (unnorm)   [unnormalized inner: opens V, Kᵀ; exp lookup; 1/√d]
//   Q = n1·Wq             [Wq matmul, opens Wq]
//   n1 = rmsnorm1(x)      [rmsnorm]
// then batch(x_a, x_b) → x. Only x (residual) + Wq/Wo (weights) + Kᵀ/V (cache)
// committed; everything else virtual.
//
// The softmax is bound by TWO checks, both in `verify_attn_half_ext`/
// `verify_attn_unnorm_inner_ext`:
//  1. **The exp values.** The lookup table is shipped with the proof, so nothing
//     used to force `outputs = exp(inputs)` and the prover simply picked the
//     attention weights. The verifier now recomputes the CANONICAL exponential
//     (`canonical_attn_exp`) of the table inputs the revealed `perm` gathers —
//     the very vector the scaled claim chains to the committed Kᵀ/Wq/x — and
//     requires the gathered outputs to equal it element-wise. The table is
//     therefore derived, not chosen.
//  2. **The normalizer.** `Σexp` is a public parameter of the requant, whose
//     identity `N = (q·D + rem)·2^-f` holds for ANY `D > 0`; the verifier checks
//     `Σⱼ table.outputs[perm[j]] == sum_exp_field`, i.e. D is the row sum of the
//     (now canonical) exp vector.
//
// Check 1 is only worth as much as the vector it is computed from, so the
// FIAT–SHAMIR ORDERING of the lookup reveal had to move with it. `perm` and the
// table are chosen with the incoming exp point already in hand, and
// `verify_lookup_chained_ext` emits its scaled claim at that same point — which
// would only pin the gathered inputs THERE, leaving a prover free to gather a
// fake input vector that merely agrees with the true scores at one known point
// and to hand over the canonical exponential OF THAT FAKE VECTOR (realizing it
// needs a short-vector search, since the fake inputs must still be bounded
// dyadics, but nothing in the argument rules it out). The onward scaled/scores
// claim is therefore emitted at a POST-REVEAL point (`post_lookup_point`), the
// same fix as `stark::wide_exp_ext`'s module-doc point 3: Schwartz–Zippel then
// pins the gathered vector itself, hence the exponential of it.
//
// What remains is the exponential's own FIDELITY, not its binding: the digit
// tables are trusted public data and the fixed-point scale is derived from the
// scores (`scaled_frac`) rather than declared, so a coarser-than-true scale
// would be reproduced identically by both sides instead of rejected. The
// reveal-based `stark::wide_exp_ext` (used by `resident::attn::sound`) pins the
// scale by construction and is the sound-by-design alternative.
//
// RoPE on Q is wired (qr = q·R, reduced back to pre-RoPE q by
// `prove_rope_chained_ext` against the public rotation R). Still single head;
// the fp8 operand cast on Q and Wk/Wv projection of K/V are the remaining
// faithfulness refinements.
// ---------------------------------------------------------------------------


#[cfg(test)]
mod tests;
