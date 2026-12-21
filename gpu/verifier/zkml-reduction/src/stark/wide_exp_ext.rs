//! **The verifier half of the extension-challenge wide-exp argument**
//! (TCB_SPLIT_MAP.md §5.2 step 2b): the softmax numerator reduced from a claim
//! on the unnormalized `exp` vector/matrix to a claim on the masked scaled
//! scores, single-row and per-query-row.
//!
//! Every check the verifier makes is here, and each is a bound on a
//! PROVER-SUPPLIED reveal:
//!
//! * [`smax_ok`] — `s_max` must be an exact dyadic of bounded magnitude, not a
//!   free field element the prover can solve a linear equation for.
//! * [`checked_delta`] — a delta wider than the budget is refused rather than
//!   wrapped; over Goldilocks the decomposer's own 64-bit guard is vacuous, so
//!   this is the only place a scale mismatch surfaces.
//! * [`absorb`] / [`post_reveal_point`] — the challenge is squeezed AFTER the
//!   delta reveal, so Schwartz–Zippel pins the whole reconstructed vector.
//! * [`exp_denominators`] — the UNFOLDED denominators the caller ties to the
//!   requant's `D`, which is what stops a dishonest prover choosing an arbitrary
//!   normalizer.
//!
//! `exp_public` / `scaled_public` recompute the public vectors from the revealed
//! DELTAS and the tables. They are `S` by force: the prover emits its claim
//! against these exact functions.
//!
//! # THE REVEAL IS THE DELTA, NOT ITS DIGITS (WIDE_EXP_REDUCTION.md §3 row A2)
//!
//! It used to be `num_digits` little-endian `u64`s per element — 64 B in the
//! Fiat-Shamir image to carry a value the census measures at 36 bits, and 86 %
//! of all reveal bytes at seq 4096. It is now ONE little-endian `u64` per
//! element: **8x smaller, and strictly sounder.**
//!
//! Sounder because the digits were never independent data. `exp_fixed_from_*`
//! is a function of the delta alone and the verifier already recomposed the
//! delta in order to build `scaled_public`, so a digit row was a REDUNDANT
//! encoding — and the redundancy was the attack surface: over
//! `p = 2^64 − 2^32 + 1` with `num_digits · digit_bits = 64` the decomposition
//! is not injective, so `delta` and `delta + p` are two digit rows denoting one
//! field element with different `exp` (the `+p` alias). A `u64` delta has no
//! such alias: `B::from` is injective below `p`, and the budget keeps it below
//! `2^62`. Every digit the argument still needs, the verifier DERIVES
//! (`exp_fixed_from_delta`); no prover-supplied digit survives anywhere.
//!
//! **Fiat-Shamir image: one `i64`, little-endian, 8 B/element.** Not narrower,
//! because the value-level cap that carries the argument is `MAX_DELTA_BITS =
//! 62`, and the 2^35 maximum in WIDE_EXP_REDUCTION.md §2b is attention-only, at
//! seq 128 only, and does not bound the LM-head/CE sites whose config is sized
//! from the data. A narrower record is a NEW public bound and needs that
//! measurement first (the doc's UNKNOWNs 4 and 5); 8 B needs none. The WIRE is
//! narrower — see [`crate::proof_wire::put_is_packed`] — because a byte string
//! is not a public bound.
//!
//! # AND THE MASK IS FACTORED OUT OF IT
//!
//! Attention masks `j > i` by ADDING `−2^CAUSAL_MASK_MAGNITUDE_LOG2`, so a
//! masked delta carried `26 + frac` bits of PUBLIC constant: ~2^47 against ~2^16
//! for a real one, on half of every `S²`. The mask is a function of the index —
//! the verifier already evaluates its MLE (`resident::attn::sound::
//! causal_mask_mle`) — so the reveal now carries the RESIDUAL
//! [`WideExpMatrixProofExt::rho`], and the exp is a public multiplexer
//! (`e = (1 − 1{masked})·exp_fixed_from_delta(rho)`). The exp vector is
//! BIT-IDENTICAL either way: at a masked position the old form underflowed to
//! zero and the new one writes zero.
//!
//! Two things it buys and one it costs:
//!
//! * the wire stops spending seven bytes per masked element on an index;
//! * a committed lookup over the reveal indexes the residual, so its table is
//!   the score range and not the `2^48` rows an admissible delta spans;
//! * the residual is SIGNED and a masked one can be ZERO, which is what
//!   [`verify_wide_exp_block_ext`]'s `c ≤ row_lo + r` clause is for. See
//!   `causal_attained::a_masked_key_cannot_be_the_attained_max`.
//!
//! Both `prove_*`, `witness_deltas` and `smax_panic` (a panic message) stayed in
//! `zkml_proto::stark::wide_exp_ext`, which re-exports this module.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::{WideExpConfig, WideExpTables};

type B = Goldilocks;
type E = crate::goldilocks::Ext;

#[derive(Clone, Debug)]
pub struct WideExpChainedProofExt {
    pub s_max: B,
    /// `rho[i]` = `(s_max - scaled_i)·2^frac`. Single-row, no causal mask, so
    /// this IS the delta and is non-negative — the signed case is the matrix
    /// form's ([`WideExpMatrixProofExt::rho`]).
    pub rho: Vec<i64>,
}

/// Canonicity + positivity budget for a revealed delta: `recompose(digits)` must
/// be `< 2^MAX_DELTA_BITS`, strictly below the Goldilocks modulus. See point 1 of
/// the module doc — with a 64-bit budget the decomposition is not injective and
/// the `+p` alias forges the softmax.
pub const MAX_DELTA_BITS: u32 = 62;
/// Bound on the revealed per-row `s_max`, as an integer at `cfg.frac_bits`.
/// Together with `MAX_DELTA_BITS` this keeps every reconstructed scaled score
/// inside the centered representable range, so field equality is integer equality.
pub const MAX_SMAX_BITS: u32 = 60;

/// The number of delta bits this config admits: the digit capacity, never more
/// than [`MAX_DELTA_BITS`].
///
/// The cap is what the per-digit range check plus the `u128` accumulation used
/// to enforce between them — `num_digits` digits each below `2^digit_bits` is
/// exactly `delta < 2^(num_digits·digit_bits)`, and the accumulator refused
/// anything at or above `2^MAX_DELTA_BITS`. Stating it as one bound is the
/// SAME accept set, on a value the verifier now has directly.
pub fn delta_budget_bits(cfg: &WideExpConfig) -> u32 {
    cfg.num_digits.saturating_mul(cfg.digit_bits).min(MAX_DELTA_BITS)
}

/// The revealed delta, if it is inside the budget.
///
/// `MAX_DELTA_BITS < 64`, so the shift cannot overflow and the bound is a plain
/// `u64` compare — where the digit form needed a `u128` accumulator precisely
/// because an over-budget ROW could wrap into a legal-looking value. Acceptance
/// still implies `delta < p`, hence `delta >= 0` as an INTEGER, hence `s_max` is
/// an upper bound on every scaled score (and the zero-delta requirement makes it
/// the attained max).
pub fn checked_delta(delta: u64, cfg: &WideExpConfig) -> Option<u64> {
    (delta < (1u64 << delta_budget_bits(cfg))).then_some(delta)
}

/// `true` iff every revealed delta is inside the budget.
pub fn deltas_in_budget(deltas: &[u64], cfg: &WideExpConfig) -> bool {
    let cap = 1u64 << delta_budget_bits(cfg);
    deltas.iter().all(|&d| d < cap)
}

/// [`deltas_in_budget`] for the mask-factored residual, **and the sign clause is
/// the load-bearing half.**
///
/// * UNMASKED position: `0 ≤ rho < 2^budget`, exactly the old delta clause. That
///   is what makes `s_max` an upper bound on every score the softmax actually
///   sums, hence (with the max-attained scan) the row max.
/// * MASKED position: `|rho| < 2^budget`. The residual there is genuinely
///   SIGNED — an above-diagonal raw score routinely exceeds the causal row max,
///   which is what the mask exists for (MEASURED: 39 124 of 130 816 masked
///   residuals negative at `L0 h0` seq 512) — so a non-negativity clause would
///   refuse honest proofs. Nothing is lost: the masked position's exp is zero by
///   [`exp_at`]'s multiplexer, and its VALUE is still pinned, by the Q·Kᵀ
///   reduction that consumes the reconstructed scaled matrix.
///
/// The magnitude bound is what keeps [`signed_field`] injective, so field equality
/// of the reconstructed scores is integer equality.
pub fn rhos_in_budget(rho: &[i64], cols: usize, mask: Option<usize>, cfg: &WideExpConfig) -> bool {
    if cols == 0 {
        return false;
    }
    let cap = 1i64 << delta_budget_bits(cfg);
    rho.iter().enumerate().all(|(i, &v)| {
        if is_masked(mask, i / cols, i % cols) { v > -cap && v < cap } else { v >= 0 && v < cap }
    })
}

/// Prover-side version of [`deltas_in_budget`] whose panic names the usual cause:
/// a `WideExpConfig` whose `frac_bits` does not match the fractional scale the

/// The largest softmax denominator a row of `cols` columns can have under `cfg`,
/// as an exact integer: `cols · 2^out_frac_bits`.
///
/// **This is the tight bound [`crate::stark::requant_ext::denominators_ok`]
/// wants**, and it is derivable from the SHAPE alone — no reveal, no tie, no
/// prover input. [`crate::wide_exp::WideExpTables::exp_fixed_from_delta`] starts
/// its rescale chain at `1.0` and every factor is `exp(-x) ≤ 1` at the same
/// scale, so each exp numerator is at most `2^out_frac_bits` and a row of `cols`
/// of them is at most this. At the reference attention shape (`cols = 2^12`,
/// `out_frac_bits = 20`) that is `2^32` — thirty bits tighter than
/// [`crate::stark::requant_ext::D_MAX_LOOSE`], and tight enough to refuse the
/// `D = 2^61` normalizer forgery (`stark::train::ext::verify_ce_grad_ext`) at the
/// requant itself, without relying on the `Σexp` tie that is the only thing
/// refusing it today.
///
/// The bound is on the HONEST value, so it is inclusive: `denominators_ok` tests
/// `d <= max_d`.
///
/// `None` when the product would not fit the requant's own `2^62` ceiling — i.e.
/// when the shape is so wide that no useful bound exists. Callers refuse rather
/// than fall back to the loose cap.
pub fn denominator_ceiling(cols: usize, cfg: &WideExpConfig) -> Option<u128> {
    if cols == 0 || cfg.out_frac_bits >= 64 {
        return None;
    }
    let ceiling = (cols as u128).checked_shl(cfg.out_frac_bits)?;
    (ceiling < (1u128 << crate::stark::requant_ext::MAX_MAG_BITS)).then_some(ceiling)
}

/// [`denominator_ceiling`] where the denominator carries an extra public power
/// of two — the faithful and decode attention paths fold `Wo`'s fp8 unscale into
/// it (`attn = U·2^-num_frac / (Σexp·2^s_wo)`), so the value the requant sees is
/// `Σexp · 2^log2_scale`, not `Σexp`.
///
/// A non-positive `log2_scale` only shrinks the denominator, so the unscaled
/// ceiling still bounds it and is returned unchanged. (An honest prover never
/// gets there: it builds the folded sum as `d << s_wo`, which requires
/// `s_wo >= 0`. The branch is here so a negative scale is a refusal-free upper
/// bound rather than an arithmetic surprise.)
///
/// `None` when the scaled product no longer fits the requant's `2^62` cap — the
/// same "no useful bound exists" refusal as the unscaled form.
pub fn denominator_ceiling_scaled(
    cols: usize,
    cfg: &WideExpConfig,
    log2_scale: i32,
) -> Option<u128> {
    let base = denominator_ceiling(cols, cfg)?;
    if log2_scale <= 0 {
        return Some(base);
    }
    let ceiling = base.checked_shl(log2_scale as u32)?;
    (ceiling < (1u128 << crate::stark::requant_ext::MAX_MAG_BITS)).then_some(ceiling)
}

/// `s_max` must be an exact dyadic at `frac_bits` of bounded magnitude — not a
/// free field element the prover can solve a linear equation for.
pub fn smax_ok(s_max: B, cfg: &WideExpConfig) -> bool {
    crate::wide::decompose_exact_dyadic::<B>(s_max, cfg.frac_bits, MAX_SMAX_BITS).is_some()
}


/// The revealed-then-challenged evaluation point for the emitted scaled claim:
/// squeezed AFTER the digits/`s_max` are absorbed, so the reconstruction is a
/// statement about the whole vector. Prover and verifier derive it identically.
pub fn post_reveal_point(transcript: &mut Transcript, n_vars: usize) -> Vec<E> {
    (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect()
}

/// Absorb the whole wide-exp reveal: the TABLES first (the config AND a digest
/// of the digit tables — [`WideExpTables::absorb`]), then `s_max`, then the
/// deltas. The tables lead because they are the statement the reveal witnesses
/// (see point 4 of the module doc); everything challenged afterwards — starting
/// with [`post_reveal_point`] — then depends on them. Prover and verifier call
/// this identically.
pub fn absorb(transcript: &mut Transcript, tables: &WideExpTables<B>, s_max: B, rho: &[i64]) {
    tables.absorb(transcript);
    transcript.absorb_field_elements(&[s_max]);
    absorb_rhos(transcript, rho);
}

/// Absorb the delta reveal: ONE little-endian `u64` per element.
///
/// **This is the repo-wide transcript fingerprint break.** It used to be
/// `num_digits` little-endian `u64`s per element (8x these bytes) — see the
/// module doc for why the extra seven eighths carried no information and one
/// forgery class.
pub fn absorb_deltas(transcript: &mut Transcript, deltas: &[u64]) {
    transcript.absorb_u64s(deltas);
}

/// [`absorb_deltas`] for the mask-factored residual: ONE little-endian two's
/// complement `i64` per element.
///
/// Byte-identical to [`absorb_deltas`] wherever `rho == delta` (every `mask:
/// None` site), so the factorisation moves the Fiat-Shamir image at the resident
/// attention cover and NOWHERE ELSE.
pub fn absorb_rhos(transcript: &mut Transcript, rho: &[i64]) {
    transcript.absorb_i64s(rho);
}

/// The public exp vector (unnormalized, fixed-point at `out_frac_bits`) from the
/// revealed deltas — the deployed softmax's exp numerators.
///
/// The digits are DERIVED from the delta inside `exp_fixed_from_delta`, so no
/// prover-supplied digit reaches the exp tables.
///
/// # `None` on a malformed table — `archive:verifier-boundary` §5.6 row 8
///
/// `exp_fixed_from_delta` indexes `int_tables[j]` for `j < cfg.num_digits`, and
/// every field of [`WideExpTables`] is `pub`, so a `cfg` that disagrees with the
/// vectors beside it is an out-of-bounds panic in BOTH profiles. This function
/// is `pub`, took the struct with no precondition in its signature, and is
/// reached from outside the crate (`zkml-proto`'s `wexp_costing` bin). The
/// screen is [`WideExpTables::shape_ok`] — the cheap structural one, NOT
/// `matches_spec`, whose whole cost this helper exists to avoid. Validity of the
/// ENTRIES is still `matches_spec`'s job and every verifier still calls it.
///
/// **No mask**: this is the door for the unmasked sites (the chained row, the
/// self-deriving [`verify_wide_exp_matrix_ext`], the LM-head/CE softmax). The
/// causal cover's exp matrix is assembled by [`exp_denominators_blocks`], which
/// carries the multiplexer.
pub fn exp_public(rho: &[i64], tables: &WideExpTables<B>) -> Option<Vec<B>> {
    if !tables.shape_ok() {
        return None;
    }
    Some(rho.iter().map(|&d| B::from(exp_at(tables, d, false))).collect())
}

/// The public (masked) scaled scores reconstructed from checked per-row deltas:
/// `scaled_i = s_max - delta_i·2^-frac` (exact, = the real scaled).
pub fn scaled_from_deltas(s_max: B, rho: &[i64], frac_bits: u32) -> Vec<B> {
    let inv = pow2::<B>(-(frac_bits as i32));
    rho.iter().map(|&d| s_max - signed_field(d) * inv).collect()
}



/// Verifier: recompute exp/scaled from the revealed digits, check the exp claim,
/// and emit the scaled claim. Returns `None` on any soundness failure.
pub fn verify_wide_exp_chained_ext(
    n_vars: usize,
    tables: &WideExpTables<B>,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &WideExpChainedProofExt,
) -> Option<EvalClaim<E>> {
    let cfg = tables.cfg;
    // RT7 (2026-08-03): the digit TABLES are a caller-supplied parameter —
    // recompute their contents from `cfg` or refuse. See
    // `WideExpTables::matches_spec` for the executed forgery. Since 2026-08-21
    // that recomputation is libm-free and the tables are also absorbed by
    // digest (`WideExpTables::absorb`): VALIDITY here, BINDING there.
    if !tables.matches_spec() {
        return None;
    }
    let n = 1usize << n_vars;
    if proof.rho.len() != n || exp_claim.point.len() != n_vars {
        return None;
    }
    // Budget: every delta strictly inside the sub-field cap ⇒ every delta ≥ 0 as
    // an integer (no field wrap), so `s_max` is an upper bound. No mask here, so
    // `rhos_in_budget` is the old unsigned clause at every position.
    if !rhos_in_budget(&proof.rho, n, None, &cfg) {
        return None;
    }
    // s_max must be a bounded exact dyadic, not a solvable free scalar.
    if !smax_ok(proof.s_max, &cfg) {
        return None;
    }
    // Max attained: some key has zero delta (its scaled score == s_max).
    if !proof.rho.iter().any(|&d| d == 0) {
        return None;
    }
    absorb(transcript, tables, proof.s_max, &proof.rho);
    // Post-reveal challenge point for the emitted scaled claim.
    let point = post_reveal_point(transcript, n_vars);

    // exp is public from the deltas: bind it to the incoming exp claim.
    let e_pub = exp_public(&proof.rho, tables)?;
    if eval_base_at_ext(&e_pub, &exp_claim.point) != exp_claim.value {
        return None;
    }
    // scaled is public from the deltas: emit the onward claim at ρ.
    let sc_pub = scaled_from_deltas(proof.s_max, &proof.rho, cfg.frac_bits);
    Some(EvalClaim { value: eval_base_at_ext(&sc_pub, &point), point })
}

// ---------------------------------------------------------------------------
// Multi-row (S-query) variant: a scaled MATRIX of `2^n_row_vars` query rows, each
// a softmax over `2^n_col_vars` keys with its OWN max/digits. exp & scaled are
// still public functions of the (per-row) revealed digits; the whole matrix's
// exp claim is checked and the scaled claim emitted in one shot. Needed for the
// prompt (all query positions) attention.
// ---------------------------------------------------------------------------


#[derive(Clone, Debug)]
pub struct WideExpMatrixProofExt {
    pub s_max: Vec<B>, // per query row
    /// `[row*cols + key]` — the delta with the PUBLIC causal mask FACTORED OUT
    /// (see [`mask_offset`]): `rho = delta − 2^(CAUSAL_MASK_MAGNITUDE_LOG2 +
    /// frac)·1{masked}`. At a site with no mask (`mask: None`) `rho` IS the
    /// delta and is non-negative; at a masked position it is the ordinary
    /// residual and **is signed**.
    pub rho: Vec<i64>,
}

/// **THE PUBLIC CAUSAL-MASK FACTORISATION, as one predicate.** `Some(row_lo)`
/// says this block's rows start at global query index `row_lo` and its columns
/// at 0, so block-local `(r, c)` is masked exactly when `c > row_lo + r`. `None`
/// says the site carries no causal mask (the LM head / CE softmax, the decode
/// row, the training backward).
///
/// Both sides derive `row_lo` from `resident::attn::sound::causal_blocks`, which
/// is a function of `n_s_vars` alone — nothing here is handed.
#[inline]
pub fn is_masked(mask: Option<usize>, r: usize, c: usize) -> bool {
    matches!(mask, Some(row_lo) if c > row_lo + r)
}

/// The masked position's public score offset, `2^CAUSAL_MASK_MAGNITUDE_LOG2` —
/// the SAME additive constant `resident::attn::sound::causal_mask_ss` writes and
/// `causal_mask_mle` evaluates, at the scaled scores' own scale.
///
/// It is what `rho` no longer carries: at `frac = 21` a masked delta is ~2^47
/// and a real one ~2^16, so before the factorisation half of every `S²` reveal
/// spent a seven-byte varint restating a fact the verifier derives from the
/// index. (And a committed lookup over the delta would need a row per
/// admissible value, i.e. 2^48 of them.)
#[inline]
pub fn mask_offset() -> B {
    pow2::<B>(crate::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32)
}

/// `rho` as a field element, balanced: a negative residual embeds as `p − |rho|`.
///
/// The budget keeps `|rho| < 2^MAX_DELTA_BITS ≪ p/2`, so this is injective and
/// field equality of the reconstructed scores is integer equality — the same
/// property the unsigned delta had from `delta < 2^62`.
#[inline]
pub fn signed_field(rho: i64) -> B {
    if rho < 0 { -B::from(rho.unsigned_abs()) } else { B::from(rho as u64) }
}

/// The exp numerator at one position: **the public multiplexer**
/// `e = (1 − 1{masked})·exp_fixed_from_delta(rho)`.
///
/// Bit-identical to the pre-factorisation `exp_fixed_from_delta(delta)`. At a
/// masked position that read the mask term out of the delta and underflowed to
/// 0 (`causal_mask_dominates` is what entitles it to); here the zero is written
/// by public construction and the residual is not consulted at all — so a
/// masked `rho` cannot buy attention weight even when it is zero, which it now
/// can be (MEASURED `rho_min = 0` at `L0 h0` seq 128).
///
/// `rho as u64` on a negative residual is a ~2^64 index; `exp_fixed_from_delta`
/// is total over `u64` (it masks digits) and this path is only reached when the
/// position is unmasked, where the budget has forced `rho ≥ 0` — but the
/// evaluation order in [`exp_denominators_blocks`] puts it before that check, so
/// it must not panic, and it does not.
#[inline]
fn exp_at(tables: &WideExpTables<B>, rho: i64, masked: bool) -> u64 {
    if masked { 0 } else { tables.exp_fixed_from_delta(rho as u64) }
}

/// Matrix twin of [`absorb`] — same tables-first ordering.
pub fn absorb_matrix(
    transcript: &mut Transcript,
    tables: &WideExpTables<B>,
    s_max: &[B],
    rho: &[i64],
) {
    tables.absorb(transcript);
    transcript.absorb_field_elements(s_max);
    absorb_rhos(transcript, rho);
}

/// The per-row softmax denominators, DERIVED from the revealed deltas, as
/// EXACT INTEGERS — together with the public exp matrix they were summed from.
///
/// This is `BREAK3_RIDERS.md` rider 2. `HeadSoftmax::denom` / `denom_field` used
/// to travel in the statement and the verifier compared them, elementwise,
/// against the row sums it had just computed itself. A value the verifier
/// computes is not a parameter, so the fields are gone and this is their one
/// source. It is called at the TOP of the per-head loop because the requant —
/// which runs before the wide-exp — is what absorbs `d_int`.
///
/// The integer form is the one `stark::requant_ext::denominators_ok` needs. It
/// equals the field sum whenever the sum is `< p`, which that predicate's
/// `d_int < 2^62` clause enforces (`2^62 < p`), so the tie the deleted loop used
/// to check now holds by construction. At `out_frac_bits = 20` and `S ≤ 2^24` an
/// honest row sums to `≤ 2^44`, so the cap is nowhere near live.
///
/// `None` on an arity mismatch — the caller has not validated the proof yet.
pub fn exp_denominators(
    n_row_vars: usize,
    n_col_vars: usize,
    tables: &WideExpTables<B>,
    rho: &[i64],
) -> Option<(Vec<B>, Vec<u128>)> {
    // §5.6 row 8. `exp_fixed_from_delta` indexes on `cfg.num_digits`, and this
    // door had no precondition in its signature — the red-team gate A-2
    // (`redteam_exp_denominators_refuses_a_table_it_was_told_not_to_trust`) used
    // to record the resulting index-out-of-bounds as a `#[should_panic]`. An
    // auditor refuses; it does not abort. The two arities are shifted here too,
    // so they are bounded by the same ceiling the rest of the statement uses.
    if !tables.shape_ok()
        || n_row_vars > zkml_verifier::sound_inference::MAX_LOG2_DIM
        || n_col_vars > zkml_verifier::sound_inference::MAX_LOG2_DIM
    {
        return None;
    }
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if rho.len() != rows * cols {
        return None;
    }
    // No mask: this door serves the decode row and the training backward, both
    // of which reveal the delta itself. The causal cover's assembly, with the
    // multiplexer, is `exp_denominators_blocks`.
    let e_int: Vec<u64> = rho.iter().map(|&d| exp_at(tables, d, false)).collect();
    let e_pub: Vec<B> = e_int.iter().map(|&e| B::from(e)).collect();
    let d_int: Vec<u128> = (0..rows)
        .map(|r| e_int[r * cols..(r + 1) * cols].iter().map(|&e| e as u128).sum())
        .collect();
    Some((e_pub, d_int))
}

/// Verifier for `prove_wide_exp_matrix_ext`. Returns the scaled-scores claim AND
/// the per-row exp sums (unfolded denominators) for the caller to bind to `D`.
pub fn verify_wide_exp_matrix_ext(
    n_row_vars: usize,
    n_col_vars: usize,
    tables: &WideExpTables<B>,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &WideExpMatrixProofExt,
) -> Option<(EvalClaim<E>, Vec<B>)> {
    // **VALIDATE THE TABLES BEFORE EVALUATING OUT OF THEM.** This is the PUBLIC
    // door — the one `verify_wide_exp_matrix_given_exp_ext`'s `pub(crate)` note
    // designates as the safe entry point — and it used to reconstruct the whole
    // exp matrix out of a caller-supplied `WideExpTables` and only reach
    // `matches_spec` inside the delegate, several dozen lines later. Every field
    // of `WideExpTables` is `pub`, so `cfg.num_digits = 8` with
    // `int_tables.len() = 1` was an index-out-of-bounds PANIC in both profiles,
    // and `cfg.digit_bits >= 64` a shift panic in debug — inside a function whose
    // contract is a verdict. `matches_spec` is total (it screens
    // `WideExpConfig::is_admissible` first), so hoisting it costs one refusal on
    // a path that was going to refuse anyway and moves NO transcript byte:
    // neither it nor `exp_public` touches the transcript. The delegate keeps its
    // own copy — it is `pub(crate)` and has other callers.
    // Red team round 17 sweep, sibling of exposure 1.
    if !tables.matches_spec() {
        return None;
    }
    let e_pub = exp_public(&proof.rho, tables)?;
    let claim = verify_wide_exp_matrix_given_exp_ext(
        n_row_vars, n_col_vars, tables, &e_pub, exp_claim, transcript, proof,
    )?;
    let cols = 1usize << n_col_vars;
    let row_sums =
        (0..1usize << n_row_vars).map(|r| e_pub[r * cols..(r + 1) * cols].iter().copied().sum());
    Some((claim, row_sums.collect()))
}

/// [`verify_wide_exp_matrix_ext`] with the public exp matrix already
/// reconstructed by the caller.
///
/// The resident attention verifier needs `exp_public` BEFORE this call — that is
/// where the softmax denominators come from and the requant absorbs them first —
/// so it reconstructs the matrix once and hands it here. Recomputing it inside
/// would double the verifier's only `O(s²)` family.
///
/// **`pub(crate)`, deliberately (redteam-bab6aba A-1).** `e_pub` is HANDED, and
/// nothing in this body relates it to `proof.rho` — an `e_pub` that is not
/// `exp_public(proof.rho)`, with a matching `exp_claim`, verifies. That
/// identity is a property of the two callers
/// (`resident::attn::sound`, `stark::attn::backward_ext`, both filling it from
/// `exp_denominators(.., &proof.rho)` one line above), not of this function,
/// so it must not sit on the crate boundary where a third caller could get it
/// wrong. Deriving-and-comparing inside would cost the very `O(s²)` the split
/// was for; the self-deriving [`verify_wide_exp_matrix_ext`] is the public door.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_wide_exp_matrix_given_exp_ext(
    n_row_vars: usize,
    n_col_vars: usize,
    tables: &WideExpTables<B>,
    e_pub: &[B],
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &WideExpMatrixProofExt,
) -> Option<EvalClaim<E>> {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    // `e_pub` is a caller argument: it must be the matrix, at this arity, or the
    // exp-claim check below is about the wrong vector.
    if e_pub.len() != rows * cols {
        return None;
    }
    // RT7 (2026-08-03): the digit TABLES are a caller-supplied parameter —
    // recompute their contents from `cfg` or refuse. This is the LM-head/CE
    // site: `resident::head::backward_sound` and `resident::model::train_sound`
    // both pass the PROVER's own tables object. See
    // `WideExpTables::matches_spec` for the executed forgery, and
    // `WideExpTables::absorb` for the digest that binds the object this check
    // validates.
    if !tables.matches_spec() {
        return None;
    }
    if exp_claim.point.len() != n_row_vars + n_col_vars {
        return None;
    }
    // `None`: the one-block door serves the sites with no causal mask.
    let claim = verify_wide_exp_block_ext(n_row_vars, n_col_vars, None, tables, transcript, proof)?;
    if eval_base_at_ext(e_pub, &exp_claim.point) != exp_claim.value {
        return None;
    }
    Some(claim)
}


/// CONTROL SWITCH (`#[cfg(test)]` of this crate only; never in a
/// proof or verifier build): the per-row `s_max` bound check of
/// [`verify_wide_exp_block_ext`]. Default ON; only a control test turns it
/// off, per thread, and the guard restores it on exit.
#[cfg(test)]
pub mod test_switch {
    use std::cell::Cell;
    thread_local! { static SMAX_OFF: Cell<bool> = const { Cell::new(false) }; }
    pub fn smax_check_off() -> bool {
        SMAX_OFF.with(|c| c.get())
    }
    pub fn with_smax_check_off<R>(f: impl FnOnce() -> R) -> R {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                SMAX_OFF.with(|c| c.set(false));
            }
        }
        SMAX_OFF.with(|c| c.set(true));
        let _r = Reset;
        f()
    }
}


/// [`verify_wide_exp_matrix_given_exp_ext`] WITHOUT the exp binding: the reveal
/// checks, the absorb, the post-reveal point and the emitted scaled claim.
///
/// **`pub(crate)`, and the exp binding is the caller's contract.** On its own
/// this says only "these deltas are in budget and each row attains its `s_max`";
/// nothing here ties them to the `exp` the av-side is chaining. The reason it
/// exists is the CAUSAL BLOCK COVER
/// (`crate::resident::attn::sound::causal_blocks`): one head's exp matrix is
/// revealed as several sub-rectangles, so the single `exp` claim is checked ONCE
/// against the assembled matrix (`exp_denominators_blocks`) instead of once per
/// block. `verify_wide_exp_matrix_given_exp_ext` is the one-block door that does
/// both, and `verify_wide_exp_matrix_ext` the self-deriving public one.
///
/// Transcript-identical to the pre-split body: the exp equality touches no
/// transcript byte, so hoisting it past the absorb moves nothing.
pub(crate) fn verify_wide_exp_block_ext(
    n_row_vars: usize,
    n_col_vars: usize,
    mask: Option<usize>,
    tables: &WideExpTables<B>,
    transcript: &mut Transcript,
    proof: &WideExpMatrixProofExt,
) -> Option<EvalClaim<E>> {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let cfg = tables.cfg;
    if !tables.matches_spec() {
        return None;
    }
    if proof.rho.len() != rows * cols || proof.s_max.len() != rows {
        return None;
    }
    // Residual budget: `rho ≥ 0` at every UNMASKED position (⇒ `s_max` bounds
    // every score the softmax sums), bounded magnitude everywhere (⇒ no `+p`
    // alias is representable). See `rhos_in_budget` for why the masked clause is
    // signed.
    if !rhos_in_budget(&proof.rho, cols, mask, &cfg) {
        return None;
    }
    #[cfg(test)]
    let smax_check = !test_switch::smax_check_off();
    #[cfg(not(test))]
    let smax_check = true;
    if smax_check && proof.s_max.iter().any(|&m| !smax_ok(m, &cfg)) {
        return None;
    }
    // **MAX-ATTAINED, AND THE ATTAINED INDEX MUST BE CAUSAL (`c ≤ row_lo + r`).**
    //
    // Before the factorisation "some delta in this row is zero" was safe on its
    // own, but only accidentally: a masked delta carried the whole `2^(26+frac)`
    // mask term and could never be zero. Factor the mask out and a masked `rho`
    // is an ordinary small residual that CAN be zero — MEASURED `rho_min = 0` at
    // `L0 h0` seq 128, and `0:13` in the seq-512 masked histogram.
    //
    // Left unchecked, a prover points the attained index at an above-diagonal
    // key whose raw score beats every causal one. Every other check still
    // passes — the reconstructed scaled matrix is UNCHANGED, so the Q·Kᵀ
    // reduction is happy — but `s_max` is overstated by the full row span, so
    // every causal `rho` grows by that span and the keys that should carry
    // weight UNDERFLOW to zero, in the limit driving the denominator to 0. The
    // fix is this one clause on public data the scan already walks: no new
    // column, no new challenge.
    for r in 0..rows {
        if !(0..cols).any(|c| proof.rho[r * cols + c] == 0 && !is_masked(mask, r, c)) {
            return None;
        }
    }
    absorb_matrix(transcript, tables, &proof.s_max, &proof.rho);
    let point = post_reveal_point(transcript, n_row_vars + n_col_vars);
    // `scaled = s_max − (rho + 2^(26+frac)·1{masked})·2^-frac`, i.e. the MASKED
    // scaled score, exactly as before the factorisation — the mask term is added
    // back here from the public index, so the caller's `causal_mask_mle`
    // subtraction and every claim downstream of it are untouched.
    let inv = pow2::<B>(-(cfg.frac_bits as i32));
    let off = mask_offset();
    let sc_pub: Vec<B> = (0..rows * cols)
        .map(|i| {
            let v = proof.s_max[i / cols] - signed_field(proof.rho[i]) * inv;
            if is_masked(mask, i / cols, i % cols) { v - off } else { v }
        })
        .collect();
    Some(EvalClaim { value: eval_base_at_ext(&sc_pub, &point), point })
}

/// [`exp_denominators`] over a CAUSAL BLOCK COVER: assemble the full `s × s`
/// public exp matrix out of the per-block reveals and sum its rows.
///
/// **The skipped positions are filled with ZERO, and the entitlement to do that
/// is `stark::layer_ext::causal_mask_dominates`, not an assumption.** Everything
/// outside the cover is strictly above the diagonal, where the public additive
/// mask `−2^CAUSAL_MASK_MAGNITUDE_LOG2` is — since it was raised to 26 —
/// provably below the whole reachable score range, so `exp_fixed_from_delta` is
/// identically 0 there for ANY data. `causal_blocks` consults that predicate and
/// hands back the single full-matrix block wherever it fails, so this function
/// never zeroes a position the mask has not actually zeroed.
///
/// The verifier is therefore not TRUSTING a zero it was handed; it is writing
/// the only value the public construction admits, and there is no proof field in
/// which a prover could say otherwise. That is the soundness delta of the cover
/// on the exp side: a class of forgery that used to be checked is now
/// unrepresentable.
///
/// `None` on any arity mismatch, an unusable table, or an over-`MAX_LOG2_DIM`
/// dimension — the caller has not validated the proof yet.
pub fn exp_denominators_blocks(
    n_s_vars: usize,
    blocks: &[(usize, usize, usize)],
    tables: &WideExpTables<B>,
    proofs: &[WideExpMatrixProofExt],
) -> Option<(Vec<B>, Vec<u128>)> {
    if !tables.shape_ok()
        || n_s_vars > zkml_verifier::sound_inference::MAX_LOG2_DIM
        || blocks.len() != proofs.len()
    {
        return None;
    }
    let s = 1usize << n_s_vars;
    let mut e_int = vec![0u64; s * s];
    for (&(nrv, ncv, row_lo), pr) in blocks.iter().zip(proofs) {
        let (rows, cols) = (1usize << nrv, 1usize << ncv);
        if pr.rho.len() != rows * cols || row_lo + rows > s || cols > s {
            return None;
        }
        for r in 0..rows {
            let (src, dst) = (r * cols, (row_lo + r) * s);
            for c in 0..cols {
                // THE MULTIPLEXER (`exp_at`). Inside the cover the masked
                // positions used to zero themselves — the mask term rode in the
                // delta and `exp_fixed_from_delta` underflowed. With the term
                // factored out the zero is written from the public index, by the
                // same entitlement (`causal_mask_dominates`) that lets the
                // positions OUTSIDE the cover stay zero two lines up.
                e_int[dst + c] = exp_at(tables, pr.rho[src + c], is_masked(Some(row_lo), r, c));
            }
        }
    }
    let e_pub: Vec<B> = e_int.iter().map(|&e| B::from(e)).collect();
    let d_int: Vec<u128> =
        (0..s).map(|r| e_int[r * s..(r + 1) * s].iter().map(|&e| e as u128).sum()).collect();
    Some((e_pub, d_int))
}

// ===========================================================================
// THE CHECK THE MASK FACTORISATION FORCED: `c*_r ≤ r`
// ===========================================================================

/// **EXECUTED FORGERY — the attained max must be a CAUSAL key.**
///
/// While the causal mask rode inside the delta, "some delta in this row is
/// zero" was a complete max-attained check, but only by accident: a masked
/// delta carried the whole `2^(CAUSAL_MASK_MAGNITUDE_LOG2 + frac)` term and
/// could not be zero. Factoring the mask out (this batch) makes a masked `rho`
/// an ordinary small residual that CAN be zero — MEASURED `rho_min = 0` at
/// `L0 h0` seq 128 on the real checkpoint, and `0:13` in that census's seq-512
/// masked histogram.
///
/// The forgery this opens is executed below: point the attained index at an
/// ABOVE-DIAGONAL key whose raw score beats every causal one in its row, and
/// restate the row against it. Every other check still passes — the budget, the
/// dyadic `s_max`, and (the point) the reconstructed scaled matrix is
/// BIT-IDENTICAL, so the Q·Kᵀ reduction downstream sees nothing at all. What
/// moves is the softmax: every causal residual grows by the full row span and
/// the keys that should carry weight UNDERFLOW to zero.
#[cfg(test)]
mod causal_attained {
    use super::*;
    use crate::wide::fixed_point_to_field;

    const CFG: WideExpConfig =
        WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 30 };

    /// One 4×4 block at `row_lo = 0`, as raw (UNMASKED) score integers at
    /// `CFG.frac_bits`. Row 1's above-diagonal key `c = 2` is the largest score
    /// in the row by ~2^22 — which is exactly the situation the causal mask
    /// exists to neutralise, and exactly what the forger wants to point at.
    fn raw_scores() -> Vec<i64> {
        let mut v = vec![0i64; 16];
        for r in 0..4 {
            for c in 0..4 {
                v[r * 4 + c] = 100_000 + 7919 * (r as i64) - 1_237 * (c as i64);
            }
        }
        v[1 * 4 + 2] = 100_000 + 7919 + (1 << 22); // the above-diagonal winner
        v
    }

    /// The MASKED scaled matrix the prover actually holds: the public
    /// `−2^CAUSAL_MASK_MAGNITUDE_LOG2` is added strictly above the diagonal.
    fn masked_scaled(raw: &[i64]) -> Vec<B> {
        let term = (1i64 << crate::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2) << CFG.frac_bits;
        (0..16)
            .map(|i| {
                let v = raw[i] - if is_masked(Some(0), i / 4, i % 4) { term } else { 0 };
                fixed_point_to_field::<B>(v < 0, v.unsigned_abs(), CFG.frac_bits)
            })
            .collect()
    }

    /// The honest reveal, built the way `prove_wide_exp_block_ext` builds it:
    /// per-row max over the MASKED scores (which is a causal key, because the
    /// mask dominates and the diagonal is inside the block), and `rho` the
    /// residual against the RAW score.
    fn honest_reveal(raw: &[i64]) -> WideExpMatrixProofExt {
        let mut s_max = Vec::new();
        let mut rho = Vec::new();
        for r in 0..4 {
            let m = (0..=r).map(|c| raw[r * 4 + c]).max().unwrap();
            s_max.push(fixed_point_to_field::<B>(false, m as u64, CFG.frac_bits));
            for c in 0..4 {
                rho.push(m - raw[r * 4 + c]);
            }
        }
        WideExpMatrixProofExt { s_max, rho }
    }

    #[test]
    fn a_masked_key_cannot_be_the_attained_max() {
        let tables = WideExpTables::<B>::new(CFG);
        let raw = raw_scores();
        let scaled = masked_scaled(&raw);
        let honest = honest_reveal(&raw);

        // CONTROL: the honest reveal verifies, and its emitted scaled claim is
        // the MASKED scaled matrix's own MLE — i.e. the factorisation put the
        // mask term back exactly where it was.
        let mut ht = Transcript::new(b"causal-attained");
        let hc = verify_wide_exp_block_ext(2, 2, Some(0), &tables, &mut ht, &honest)
            .expect("control: the honest block reveal verifies");
        assert_eq!(
            hc.value,
            eval_base_at_ext(&scaled, &hc.point),
            "the emitted claim must be the MASKED scaled matrix, unchanged by the factorisation"
        );

        // THE FORGERY. Row 1's above-diagonal key `c = 2` beats every causal key
        // in the row; restate the row against IT. `rho' = rho + shift` with
        // `shift = raw[1][2] − s_max[1]`, so `rho'[1][2] = 0`.
        let shift = raw[1 * 4 + 2] - (0..=1).map(|c| raw[4 + c]).max().unwrap();
        assert!(shift > 0, "fixture: the above-diagonal key must beat the causal max");
        let mut forged = honest.clone();
        forged.s_max[1] += signed_field(shift) * pow2::<B>(-(CFG.frac_bits as i32));
        for c in 0..4 {
            forged.rho[4 + c] += shift;
        }
        assert_eq!(forged.rho[4 + 2], 0, "the attained index is now the MASKED key c=2 > r=1");

        // EVERY OTHER CHECK STILL PASSES.
        assert!(rhos_in_budget(&forged.rho, 4, Some(0), &CFG), "budget: unaffected");
        assert!(forged.s_max.iter().all(|&m| smax_ok(m, &CFG)), "s_max: still a bounded dyadic");
        for r in 0..4 {
            assert!(
                forged.rho[r * 4..(r + 1) * 4].iter().any(|&d| d == 0),
                "the PRE-FIX max-attained scan (`some rho is zero`) accepts row {r}"
            );
        }
        // …AND THE SCORE SIDE IS BIT-IDENTICAL. This is why nothing downstream
        // catches it: `s_max' − rho'·2^-frac = s_max − rho·2^-frac` term by term,
        // so the Q·Kᵀ reduction is handed the same matrix.
        let inv = pow2::<B>(-(CFG.frac_bits as i32));
        for i in 0..16 {
            let rec = |p: &WideExpMatrixProofExt| {
                let v = p.s_max[i / 4] - signed_field(p.rho[i]) * inv;
                if is_masked(Some(0), i / 4, i % 4) { v - mask_offset() } else { v }
            };
            assert_eq!(rec(&forged), rec(&honest), "reconstruction moved at {i}");
            assert_eq!(rec(&honest), scaled[i], "…and it is the real masked score");
        }

        // WHAT IT BUYS: the causal keys of row 1 are driven out of the softmax.
        // `s_max` is overstated by the full row span, so their residuals grow
        // past the exp table's reach and the numerators underflow to zero — in
        // the limit the row's denominator is 0.
        let exp_of = |p: &WideExpMatrixProofExt, i: usize| {
            exp_at(&tables, p.rho[i], is_masked(Some(0), i / 4, i % 4))
        };
        assert!((0..=1).all(|c| exp_of(&honest, 4 + c) > 0), "control: both causal keys weigh");
        assert!(
            (0..4).all(|c| exp_of(&forged, 4 + c) == 0),
            "the forgery must actually empty the row — otherwise it is not the attack"
        );

        // THE VERDICT. `c ≤ row_lo + r` is the only clause that sees it.
        let mut vt = Transcript::new(b"causal-attained");
        assert!(
            verify_wide_exp_block_ext(2, 2, Some(0), &tables, &mut vt, &forged).is_none(),
            "a MASKED key was declared the attained row max and the block verified"
        );

        // …and the clause is a RANGE, not a blanket refusal: the same reveal at a
        // site with no causal mask (`None`) has no above-diagonal key to refuse,
        // so it is admissible there.
        let mut nt = Transcript::new(b"causal-attained");
        assert!(
            verify_wide_exp_block_ext(2, 2, None, &tables, &mut nt, &forged).is_some(),
            "with no mask every index is attainable and the same reveal must pass"
        );
    }
}

/// CONTROL for the root-crate test `wide_exp_rejects_free_smax_forgery`
/// (K3FIX). The switch lives under `#[cfg(test)]` of this crate only, so the
/// control runs here: the same forgery (an `s_max` solved over all K
/// coordinates of the extension field, K = `EXT_DEGREE`) passes every other
/// check and is refused by the `s_max` bound alone.
#[cfg(test)]
mod smax_control {
    use super::*;
    use crate::goldilocks::{ext_coords, ext_from_coords, EXT_DEGREE as K};
    use crate::wide_exp::score_deltas;
    use ark_ff::{Field, UniformRand, Zero};
    use ark_std::test_rng;

    const CFG: WideExpConfig =
        WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 30 };

    fn eq_weight(i: usize, n: usize, z: &[E]) -> E {
        let mut e = vec![B::from(0u64); n];
        e[i] = B::from(1u64);
        eval_base_at_ext(&e, z)
    }

    #[test]
    fn the_smax_bound_alone_refuses_the_k_coordinate_forgery() {
        let (n_row_vars, n_col_vars) = (2usize, 2usize);
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
        let tables = WideExpTables::<B>::new(CFG);
        let mut scaled = Vec::new();
        for r in 0..rows {
            for i in 0..cols {
                let m = if i == 0 { 30_000 + 1000 * r as i64 } else { 30_000 - 2000 * i as i64 };
                scaled.push(crate::wide::fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), CFG.frac_bits));
            }
        }
        let (mut s_max, mut deltas) = (Vec::new(), Vec::<i64>::new());
        for r in 0..rows {
            let (m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], &CFG);
            s_max.push(m);
            deltas.extend(d.iter().map(|&v| v as i64));
        }
        let mut rng = test_rng();
        let point: Vec<E> = (0..n_row_vars + n_col_vars)
            .map(|_| ext_from_coords(core::array::from_fn(|_| B::rand(&mut rng))))
            .collect();
        let true_at = eval_base_at_ext(&scaled, &point);
        let mut forged = deltas.clone();
        forged[cols + 2] ^= 0b1010;
        let recon = |sm: &[B]| -> Vec<B> {
            (0..rows * cols)
                .map(|i| sm[i / cols] - B::from(forged[i]) * pow2::<B>(-(CFG.frac_bits as i32)))
                .collect()
        };
        let drift = eval_base_at_ext(&recon(&s_max), &point) - true_at;
        assert!(!drift.is_zero(), "the forged delta moves the scaled claim");

        // K x K base solve: sum_r t_r * c_r = -drift, coordinate by coordinate.
        let c: Vec<E> = (0..rows)
            .map(|r| (0..cols).map(|i| eq_weight(r * cols + i, rows * cols, &point)).sum())
            .collect();
        let dc = ext_coords(&drift);
        let mut m: Vec<Vec<B>> =
            (0..K).map(|co| (0..K).map(|r| ext_coords(&c[r])[co]).collect()).collect();
        let mut t: Vec<B> = dc.iter().map(|&d| -d).collect();
        for col in 0..K {
            let piv = (col..K).find(|&r| !m[r][col].is_zero()).expect("generic point");
            m.swap(col, piv);
            t.swap(col, piv);
            let inv = m[col][col].inverse().unwrap();
            for cc in col..K {
                m[col][cc] *= inv;
            }
            t[col] *= inv;
            for r in 0..K {
                if r != col && !m[r][col].is_zero() {
                    let f = m[r][col];
                    for cc in col..K {
                        let d = m[col][cc] * f;
                        m[r][cc] -= d;
                    }
                    let d = t[col] * f;
                    t[r] -= d;
                }
            }
        }
        let mut forged_smax = s_max.clone();
        for r in 0..K {
            forged_smax[r] += t[r];
        }
        assert_eq!(eval_base_at_ext(&recon(&forged_smax), &point), true_at, "exact fit, all {K} coordinates");

        let e_pub = exp_public(&forged, &tables).expect("well-formed fixture tables");
        let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };
        let proof = WideExpMatrixProofExt { s_max: forged_smax, rho: forged };
        let mut ct = Transcript::new(b"wide-exp-smax");
        let off = test_switch::with_smax_check_off(|| {
            verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &exp_claim, &mut ct, &proof)
        });
        assert!(off.is_some(), "CONTROL: with the s_max bound off the forged proof must verify");
        let mut vt = Transcript::new(b"wide-exp-smax");
        assert!(
            verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &exp_claim, &mut vt, &proof).is_none(),
            "REFUSED by the s_max bound (smax_ok): the forged s_max is not a bounded dyadic"
        );
    }
}
