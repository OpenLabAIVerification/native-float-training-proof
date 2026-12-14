//! **The CANONICAL exponential** — the derivation the softmax verifier checks a
//! prover's lookup table against, and the magnitude bounds that make it total.
//!
//! Crossed with `stark::attn::ext::verify_softmax_chained_ext`
//! (TCB_SPLIT_MAP.md §5.2 step 5), which was that verifier's ONLY remaining
//! out-edge. It belongs on this side of the line by its nature rather than by
//! its call graph: `canonical_attn_exp` is a public, deterministic function of
//! the (masked) scaled scores ALONE, so the softmax table is DERIVED rather than
//! read off the proof. That is the same defect class as VERIFIER_BOUNDARY.md
//! §5.4's findings #5/#6/#9 (a constant-42 "SiLU" verified) and TCB_SPLIT_MAP.md
//! §6.1's `silu_table` — and here it is already closed, which is exactly why the
//! derivation has to be in the auditor's TCB and not in the prover's crate.
//!
//! Semantics = the deployed softmax's: `exp(scaled − max)` at fixed point, via
//! the public digit tables (`wide_exp::WideExpTables::exp_fixed_from_digits`,
//! the same integer rescale chain `wide_exp`/`resident::attn::sound` use). The max
//! shift keeps it in range and cancels in `attn = Σexp·V·Wo / Σexp`, which is
//! why an arbitrary-but-fixed output scale is sound.
//!
//! The prover-side rest of `stark::layer_ext` — `bf16_vec_frac`,
//! `canonical_attn_exp_table` (it BUILDS a `Table` and the `exp_mat` witness),
//! and the layer assembly — stayed in `zkml-proto` and re-exports these.

use crate::goldilocks::Goldilocks;

type B = Goldilocks;

/// Bits per digit of the canonical exponential's digit tables.
pub const ATTN_EXP_DIGIT_BITS: u32 = 8;

/// Digit positions (`DIGIT_BITS·NUM_DIGITS` must cover any in-budget delta).
pub const ATTN_EXP_NUM_DIGITS: u32 = 8;

/// Fixed-point scale of the canonical exp OUTPUTS. Arbitrary but public: a
/// common factor on every exp cancels against the `Σexp` denominator. Kept at 20
/// (not the `wide_exp` default 30) so `|q|·D` stays inside `stark::requant_ext`'s
/// uniqueness cap at Llama-1B sequence lengths.
///
/// DECLARED HERE, and re-exported by `zkml_proto::attention` and
/// `zkml_proto::stark::attn::base`. It used to be declared in `attention` and
/// re-exported here; the direction flipped when this cluster crossed, because a
/// constant the AUDITOR reads cannot live in the prover. There is still exactly
/// ONE definition — which is the property that matters: the three copies that
/// preceded it diverged (30 vs 20) and the real checkpoint hit the cap.
pub const ATTN_EXP_OUT_FRAC_BITS: u32 = 20;

/// Causal-mask magnitude (value scale): above the whole REACHABLE score range,
/// and large enough that the wide-exp digit tables map masked deltas to EXACTLY
/// zero (at [`ATTN_EXP_OUT_FRAC_BITS`] = 20 the smallest representable exp is
/// `2^-20`, so any factor `exp(-x)` with `x >= ~14` nats rounds to 0).
///
/// # RAISED 14 → 26, 2026-08-25 — THE MASK WAS NOT BINDING
///
/// The old doc said "far above any reachable score range". It was not. The
/// scores this mask is subtracted from are `c·(Q·Kᵀ)` with fp8 operands, so
/// their reachable magnitude is
/// `2^n_dim_vars · FP8_MAX² · 2^-⌊n_dim_vars/2⌋ ≈ 2^(17.62 + ⌈n_dim_vars/2⌉)`
/// — `2^20.6` at Llama-3.2-1B's `d_head = 64`, i.e. **six bits ABOVE the old
/// `2^14` mask**. `attention::the_causal_mask_magnitude_keeps_real_margin_over_
/// the_zeroing_threshold` measured its "8 bits of margin" against a fixture
/// whose operands are `|x| ≤ 3`, so it never saw the range.
///
/// EXECUTED, not hypothesised: the resident sound inference fixture at `L = 2`
/// in the amplifying regime (`resident::model::sound::tests::
/// whole_model_inference_chains_to_committed_x0`, `nq = 2, nkv = 2`) produced
/// `scaled[1][2] = 421376` at a position STRICTLY ABOVE THE DIAGONAL — the
/// maximum of its row — so the softmax gave a FUTURE key `exp = 2^20`, the
/// largest weight representable, and the proof VERIFIED. Causality was a
/// property of the data, not of the protocol.
///
/// [`causal_mask_dominates`] is the predicate the new value satisfies. Budget:
/// the masked delta needs `CAUSAL_MASK_MAGNITUDE_LOG2 + frac_bits` bits, 48 at
/// `d_head = 256`, against `MAX_DELTA_BITS = 62` and a digit capacity of 64.
///
/// DECLARED HERE for the same reason as [`ATTN_EXP_OUT_FRAC_BITS`]: it is the
/// value `resident::attn::sound::causal_mask_spec` RECOMPUTES the public mask
/// from, so the auditor reads it and it cannot live in the prover.
/// `zkml_proto::attention` re-exports it.
pub const CAUSAL_MASK_MAGNITUDE_LOG2: u32 = 26;

/// `⌈log2⌉` of the largest `|c·(Q·Kᵀ)|` an attention head of head-dim
/// `2^n_dim_vars` can reach with fp8 operands: `2^n_dim_vars` products of two
/// values `≤ FP8_MAX = 448`, scaled by `c = 2^-⌊n_dim_vars/2⌋`.
///
/// `2·log2(448) = 17.61`, rounded up to 18.
pub fn reachable_scaled_score_log2(n_dim_vars: usize) -> u32 {
    18 + n_dim_vars.div_ceil(2) as u32
}

/// **Is the public causal mask BINDING at this head dim?** — i.e. is every
/// above-diagonal `scaled` score provably below every on-or-below-diagonal one
/// by enough that `exp_fixed_from_delta` is identically zero there?
///
/// A pure function of the public head dim: `2^CAUSAL_MASK_MAGNITUDE_LOG2` must
/// clear twice [`reachable_scaled_score_log2`] (so the masked value is below the
/// row max) with one more bit to spare (so the surviving gap is at least
/// `2^(mask-1)` in value units, which is ~5 orders of magnitude past the
/// zeroing threshold the margin test brackets at `k ≈ 3..6`).
///
/// This is what
/// `zkml_reduction::resident::attn::sound::causal_blocks` consults before it
/// SKIPS any position: skipping is only sound where the skipped `exp` is zero
/// by public construction, and that is exactly this predicate.
pub fn causal_mask_dominates(n_dim_vars: usize) -> bool {
    CAUSAL_MASK_MAGNITUDE_LOG2 >= reachable_scaled_score_log2(n_dim_vars) + 2
}

/// The wide-exp digit config an attention head of head-dim `2^n_dim_vars` uses —
/// the ONE definition behind `zkml_proto::attention::AttentionConfig::with_causal`
/// and `resident::attn::sound::wide_exp_tables_spec`.
///
/// It is here rather than in `attention` because the second of those is the
/// AUDITOR recomputing a public parameter it refuses to accept from the prover
/// (`public_params_match_specs`), and the whole content of that check is that
/// both sides read the same definition. Two copies of this function would be the
/// divergence [`ATTN_EXP_OUT_FRAC_BITS`]'s doc describes, one level up.
pub fn attn_exp_cfg(n_dim_vars: usize) -> crate::wide_exp::WideExpConfig {
    assert!(n_dim_vars % 2 == 0, "head_dim must be a power of 4 for an exact 1/sqrt(d)");
    // **AND THE MASK MUST STILL BIND AT THIS HEAD DIM.** Both call sites of
    // [`causal_mask_dominates`] (`resident::attn::sound::causal_blocks`) DEGRADE
    // when it is false — they stop skipping, which keeps the PROOF honest about
    // the forward that ran but leaves that forward non-causal, and a
    // wrong-output-verifies is exactly what the 2026-08-25 bug was
    // (`full_zkp_training@8ce4b36f:cpu/docs/findings/field-bound-sweep-2026-09-23.md` §3.2). Refused where the
    // config is BUILT, so no arm can quietly run the degraded regime.
    assert!(
        causal_mask_dominates(n_dim_vars),
        "the causal mask 2^{CAUSAL_MASK_MAGNITUDE_LOG2} does not dominate a reachable scaled \
         score of 2^{} at head_dim 2^{n_dim_vars} — it needs two bits over it, or an \
         above-diagonal key can take the row maximum and the forward this proves is not causal",
        reachable_scaled_score_log2(n_dim_vars),
    );
    crate::wide_exp::WideExpConfig {
        digit_bits: 8,
        // Scores are bounded by seq_len · fp8_max² (~2^(n_seq+18)); deltas need
        // n_seq + 18 + scaled_frac bits, plus the causal mask magnitude when
        // enabled: 8 digits (64 bits) covers every realistic head shape.
        num_digits: 8,
        frac_bits: crate::scale::FP8_PRODUCT_FRAC_BITS + (n_dim_vars as u32) / 2,
        out_frac_bits: ATTN_EXP_OUT_FRAC_BITS,
    }
}

// Magnitude budget for a delta `max - scaled` (strictly below the field, so the
// integer it denotes is unique and non-negative — the `+p` alias of
// `stark::wide_exp_ext`'s point 1).
crate::field_bound! {
    /// Magnitude budget for a delta `max - scaled`. TWIN of
    /// `stark::attn::base::ATTN_EXP_MAX_DELTA_BITS`; read the note there. 62 is the
    /// Goldilocks ceiling, so it admits ~half the field and the declared
    /// `max_admitted_fraction` says so.
    name: attn_exp_max_delta,
    bits: 62,
    fields: [crate::goldilocks::Goldilocks],
    max_admitted_fraction: 0.51,
    const_bits_ident: ATTN_EXP_MAX_DELTA_BITS,
    predicate_ident: attn_exp_max_delta_admits,
    test_mod_ident: attn_exp_max_delta_field_bound,
}

crate::field_bound! {
    /// Magnitude budget when decoding a scaled score as an exact dyadic. TWIN of
    /// `stark::attn::base::ATTN_EXP_MAG_BITS` — "fix one, grep for siblings"
    /// (GATE_DISCIPLINE.md §6): both twins now carry the same generated gates, so
    /// moving one without the other fails the build's own arithmetic.
    name: attn_exp_mag,
    bits: 54,
    fields: [crate::goldilocks::Goldilocks],
    max_admitted_fraction: 0.002,
    const_bits_ident: ATTN_EXP_MAG_BITS,
    predicate_ident: attn_exp_mag_admits,
    test_mod_ident: attn_exp_mag_field_bound,
}

/// Cap on the fractional-scale scan.
pub const ATTN_EXP_MAX_FRAC: u32 = 48;

/// The coarsest fixed-point scale at which EVERY value is an exact dyadic of
/// magnitude `< 2^ATTN_EXP_MAG_BITS`, or `None` if there is no such scale `≤
/// ATTN_EXP_MAX_FRAC`. Deterministic and public: it reads only the values.
///
/// ## The `.all()` form is load-bearing here (M0_REVIEW claim 6, sibling sweep)
/// This used to be a per-element scan with a probe at the running `best`. That
/// probe is a modular coin flip for any value that is NOT a bounded dyadic in the
/// window: at this cap it lands `Some` with probability ≈ 2^55/p ≈ 2^-9 — 2^22
/// times likelier than in the `field_finest_frac` twins — and one hit silently
/// pins the whole vector to a too-coarse scale. And unlike those twins the
/// uniqueness argument does not even hold: `ATTN_EXP_MAG_BITS + ATTN_EXP_MAX_FRAC
/// = 102 ≫ 62`, so a spurious early acceptance is not guaranteed to be a genuine
/// coarser representation of the same rational. Accepting an `f` only as a
/// CONJUNCTION over every element is what makes the loose cap safe (the same
/// cap↔form coupling documented in
/// `examples/stark_train_model_bench.rs::finest_frac_bounded`): an alias must now
/// hit every element at the same `f`. Fail-closed: no conjunction ⇒ `None`, and
/// the caller declines to prove.
pub fn scaled_frac(v: &[B]) -> Option<u32> {
    (0..=ATTN_EXP_MAX_FRAC)
        .find(|&f| v.iter().all(|x| crate::wide::decompose_exact_dyadic::<B>(*x, f, ATTN_EXP_MAG_BITS).is_some()))
}

/// The canonical UNNORMALIZED softmax numerators of a (masked) scaled-score
/// vector, as fixed-point integers at `ATTN_EXP_OUT_FRAC_BITS`:
/// `exp_j = round(exp(scaled_j − max_i scaled_i)·2^out_frac)` computed by the
/// public digit-table chain. `None` if the scores are not exact dyadics of
/// bounded magnitude at a common scale, or if a delta exceeds the budget —
/// both of which make the exponential undefined rather than merely large.
///
/// Masked keys (offset by `−2^CAUSAL_MASK_MAGNITUDE_LOG2`) underflow to exactly
/// 0 here, so the causal mask is a CONSEQUENCE of the exponential rather than a
/// stipulation about the table.
pub fn canonical_attn_exp_ints(scaled: &[B]) -> Option<Vec<u64>> {
    if scaled.is_empty() {
        return None;
    }
    // Decode every score to the signed INTEGER it denotes at the common scale.
    // (Field elements cannot be compared directly: a fractional dyadic like
    // 3·2^-9 is a modular inverse, nowhere near the centered small values.)
    let frac = scaled_frac(scaled)?;
    let mut ints = Vec::with_capacity(scaled.len());
    for &v in scaled {
        let (sign, mag) = crate::wide::decompose_exact_dyadic::<B>(v, frac, ATTN_EXP_MAG_BITS)?;
        ints.push(if sign { -(mag as i128) } else { mag as i128 });
    }
    let s_max = *ints.iter().max().expect("non-empty");
    let cfg = crate::wide_exp::WideExpConfig {
        digit_bits: ATTN_EXP_DIGIT_BITS,
        num_digits: ATTN_EXP_NUM_DIGITS,
        frac_bits: frac,
        out_frac_bits: ATTN_EXP_OUT_FRAC_BITS,
    };
    let tables = crate::wide_exp::WideExpTables::<B>::new(cfg);
    let total_bits = (ATTN_EXP_DIGIT_BITS * ATTN_EXP_NUM_DIGITS) as usize;
    let mut out = Vec::with_capacity(scaled.len());
    for &m in &ints {
        // delta = (max − score)·2^frac: non-negative by construction, and required
        // strictly inside the budget so the digit row denotes it uniquely.
        let delta = (s_max - m) as u128;
        if delta >= (1u128 << ATTN_EXP_MAX_DELTA_BITS) {
            return None;
        }
        let digits = crate::wide::decompose_digits(delta as u64, total_bits, ATTN_EXP_DIGIT_BITS as usize);
        out.push(tables.exp_fixed_from_digits(&digits));
    }
    Some(out)
}

/// [`canonical_attn_exp_ints`] embedded in the field — the exp vector the layer's
/// lookup table MUST produce.
pub fn canonical_attn_exp(scaled: &[B]) -> Option<Vec<B>> {
    Some(canonical_attn_exp_ints(scaled)?.into_iter().map(B::from).collect())
}

#[cfg(test)]
mod causal_mask_binds;
