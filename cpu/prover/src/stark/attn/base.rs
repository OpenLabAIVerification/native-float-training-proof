//! STARK bet, WS1: the commit-nothing attention inner spine, field-generic.
//!
//! Attention (decode, 1 query row against S keys, one head):
//!   scores = Q · Kᵀ           (1×d · d×S = 1×S)
//!   scaled = scores · 2^-(½·n_dim)        (exact 1/√d)
//!   exp    = table[scaled]                (softmax nonlinearity)
//!   P      = exp · (1/Σexp)               (normalize)
//!   O      = P · V            (1×S · S×d = 1×d)
//!
//! Backward `EvalClaim` walk (this module), from a claim on O:
//!   o_claim → [AV, both operands virtual] → p_claim
//!           → [softmax] → scores_claim
//!           → [QKᵀ, both operands virtual] → (q_claim, kᵀ_claim)
//! with v_claim falling out of the AV step. Q, Kᵀ, V are the block's committed
//! anchors (their claims are checked against the commitments by the caller);
//! scores, scaled, exp, P are ALL virtual — never committed, never opened.
//!
//! Two mechanics are new vs the MLP spine (`stark::mlp::base`):
//!   1. `matmul_virtual`: a bilinear matmul reduction where BOTH operands are
//!      virtual (QKᵀ, AV) — reduces a C-claim to claims on BOTH A and B, no PCS.
//!   2. commit-nothing softmax: the sum Σexp is bound by a sum-check against the
//!      all-ones poly (`sum_virtual`, replacing `reduce::prove_sum`'s Pedersen
//!      binding); the reciprocal r is a field identity r·Σexp=1; the two
//!      resulting claims on `exp` (one from P=r·exp, one from the sum) are fused
//!      to a single claim by a two-point batching sum-check (`batch_two`); the
//!      1/√d scale is claim-value arithmetic. No `scale_commitment`.
//!
//! The whole inner walk is PCS-agnostic (pure sumcheck + lookup); only the
//! Q/Kᵀ/V anchor open touches the PCS, so the same argument runs over
//! Ligero/Goldilocks and Hyrax/BN254 (see tests).
//!
//! # The softmax exp table is prover-supplied, and is now BOUND (2026-07-27)
//!
//! [`verify_softmax_chained`] — reached from
//! `stark::block::verify_attention_block` — verified the attention exp lookup
//! with NO binding at all: the table ships with the proof and every other check
//! (the `Σexp` sum-check, `r·Σexp = 1`, the two-point batch, the `perm` reveal)
//! is satisfied by whatever table it is, because they are all recomputed from
//! that same table. This is the BASE-FIELD sibling of the `stark::attn::ext`
//! forgery closed by `2f02492`, which is itself the sibling of the
//! `stark::layer_ext` one; nobody grepped for it either time. Executed and
//! ACCEPTED at both field sizes — see the gates
//! `attention_inner_exp_table_must_be_the_exponential_{goldilocks,bn254}`.
//!
//! ## Why the fix is a FIELD-GENERIC recomputation and not a port
//!
//! `stark::layer_ext::canonical_attn_exp`, the recomputation that closed the two
//! ext-side instances, is hard-typed to Goldilocks, so three options were open.
//!
//!  * *Bind at the caller* — rejected. It would only work if this spine could
//!    only ever be instantiated at one field. It cannot: `verify_attention_inner`
//!    is reached from `stark::block::verify_attention_block`, and BOTH are
//!    instantiated at `Goldilocks` (Ligero) AND `ark_bn254::Fr` (Hyrax) in their
//!    own tests, plus `Goldilocks` in `full_zkp_training@12c5badc:examples/stark_ext_spine_bench.rs`. A
//!    caller-side bind would leave whichever field the caller did not cover.
//!  * *Deprecate as dead* — rejected. The path is only reached from tests and
//!    that bench today (severity is LATENT, not live), but it is the WS1
//!    field-generic/PCS-generic reference the ext spine is differentially
//!    benchmarked against, and it is live code with live callers; leaving a
//!    forging-open verifier in it is exactly how the ext instance survived.
//!  * *Make the recomputation field-generic* — chosen. Everything it needs is
//!    already generic (`wide::decompose_exact_dyadic::<F>`,
//!    `wide_exp::WideExpTables<F>`, whose `exp_fixed_from_digits` is pure
//!    integer arithmetic), and the budgets are stated against a constant that is
//!    strictly under 64 — compile-time asserted — rather than against a
//!    Goldilocks-specific one, so `decompose_exact_dyadic` never degenerates
//!    into the total predicate the `SOUNDNESS.md` field-swap class is about.
//!    The forgery closes at BOTH sizes (both gates run); the residual FIDELITY
//!    weakness of a u64 budget in a 64-bit field is measured, not asserted away,
//!    in `canonical_exp_budget_aliases_over_a_64_bit_field` and section 3b.
//!
//! The cost of the choice is a second copy of the recomputation
//! (`stark::layer_ext`'s is owned by another workstream and cannot be deleted
//! here). `attn_exp_matches_stark_layer_ext` pins the two to each other on
//! shared inputs so they cannot drift; collapsing `stark::layer_ext`'s into this
//! generic one is a mechanical follow-up.

use crate::lookup::{self, ChainedLookupProof, Table};
use crate::matmul::{EvalClaim, Matrix};
use crate::sumcheck::{self, SumcheckProof};
use crate::transcript::Transcript;
use crate::wide::pow2;
use ark_ff::PrimeField;
use ark_poly::{DenseMultilinearExtension, Polynomial};

// **The VERIFIER half of the five field-generic reduction primitives lives in
// `zkml_reduction::stark::attn::base`** (TCB_SPLIT_MAP.md §5.2 step 3):
// `verify_matmul_virtual`, `verify_matmul_public_b`, `verify_sum_virtual`,
// `verify_batch_two`, `verify_batch_n`, their proof structs, and the `S` helpers
// `eq_weights` / `eq_eval` / `mle` — the equality-indicator MLE the verifier
// must COMPUTE (it is public) rather than read. Re-exported, so every call site
// is unchanged and no transcript byte moves.
//
// `verify_softmax_chained` and `verify_attention_inner` stayed: they need
// `lookup::Table` content checks and the `field_bound!` magnitude consts, and
// `field_bound!` is still defined in this crate (see the note in
// TCB_SPLIT_MAP.md §5.2 on what that blocks).
pub use zkml_reduction::stark::attn::base::*;




// ---------------------------------------------------------------------------
// 1. Bilinear matmul, both operands virtual.
// ---------------------------------------------------------------------------


/// Reduce a claim on C = A·B (A: a_rows×k, B: k×b_cols) to claims on BOTH A and
/// B — neither is committed. `c_claim.point` is `[cols(B) ++ rows(A)]`. Returns
/// (a_claim @ [k_point ++ rows(A)], b_claim @ [cols(B) ++ k_point]).
pub fn prove_matmul_virtual<F: PrimeField>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, EvalClaim<F>, MatmulVirtualProof<F>) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    assert_eq!(c_claim.point.len(), b.n_col_vars + a.n_row_vars, "C claim point layout");
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let n_k = 1usize << a.n_col_vars;
    let (a_rows, b_cols) = (1usize << a.n_row_vars, 1usize << b.n_col_vars);
    let eq_row = eq_weights(r_i);
    let eq_bcol = eq_weights(r_j);
    let f: Vec<F> = (0..n_k).map(|k| (0..a_rows).fold(F::zero(), |s, i| s + eq_row[i] * a.get(i, k))).collect();
    let g: Vec<F> = (0..n_k).map(|k| (0..b_cols).fold(F::zero(), |s, j| s + eq_bcol[j] * b.get(k, j))).collect();
    let (sum, sumcheck, k_point, a_final, b_final) =
        sumcheck::prove(&mle(a.n_col_vars, f), &mle(a.n_col_vars, g), transcript);
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the C claim");

    let a_point: Vec<F> = k_point.iter().chain(r_i.iter()).copied().collect();
    let b_point: Vec<F> = r_j.iter().chain(k_point.iter()).copied().collect();
    (
        EvalClaim { point: a_point, value: a_final },
        EvalClaim { point: b_point, value: b_final },
        MatmulVirtualProof { sumcheck, a_final, b_final },
    )
}


// ---------------------------------------------------------------------------
// 1b. Matmul against a PUBLIC operand B (no commitment, no B-claim): the
//     verifier recomputes B's restriction itself. This is the reduction for
//     any fixed public linear map C = A·B -- e.g. RoPE (a public per-position
//     rotation matrix). Only A is virtual; a C-claim reduces to an A-claim.
// ---------------------------------------------------------------------------


/// Reduce a claim on C = A·B (B public) to a claim on A. `c_claim.point` is
/// `[cols(B) ++ rows(A)]`; returns the A-claim at `[k_point ++ rows(A)]`.
pub fn prove_matmul_public_b<F: PrimeField>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, MatmulPublicBProof<F>) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    assert_eq!(c_claim.point.len(), b.n_col_vars + a.n_row_vars, "C claim point layout");
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let n_k = 1usize << a.n_col_vars;
    let (a_rows, b_cols) = (1usize << a.n_row_vars, 1usize << b.n_col_vars);
    let eq_row = eq_weights(r_i);
    let eq_bcol = eq_weights(r_j);
    let f: Vec<F> = (0..n_k).map(|k| (0..a_rows).fold(F::zero(), |s, i| s + eq_row[i] * a.get(i, k))).collect();
    let g: Vec<F> = (0..n_k).map(|k| (0..b_cols).fold(F::zero(), |s, j| s + eq_bcol[j] * b.get(k, j))).collect();
    let (sum, sumcheck, k_point, a_final, _b_final) =
        sumcheck::prove(&mle(a.n_col_vars, f), &mle(a.n_col_vars, g), transcript);
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the C claim");
    let a_point: Vec<F> = k_point.iter().chain(r_i.iter()).copied().collect();
    (EvalClaim { point: a_point, value: a_final }, MatmulPublicBProof { sumcheck, a_final })
}


// ---------------------------------------------------------------------------
// 2. Commit-nothing sum: Σ_x f(x) = S, reduced to a claim on f.
// ---------------------------------------------------------------------------

/// Prove `Σ_x f(x) = claimed_sum` and reduce to a claim `f(point)`, via a
/// sum-check of f against the all-ones poly (whose MLE is the constant 1, so
/// the reduced product is just f(point)). No commitment — the returned f-claim
/// is bound upstream. Replaces `reduce::prove_sum`'s Pedersen binding.
pub fn prove_sum_virtual<F: PrimeField>(
    f: &[F],
    n_vars: usize,
    transcript: &mut Transcript,
) -> (F, EvalClaim<F>, SumcheckProof<F>) {
    let ones = vec![F::one(); 1usize << n_vars];
    let (sum, proof, point, f_final, one_final) =
        sumcheck::prove(&mle(n_vars, f.to_vec()), &mle(n_vars, ones), transcript);
    debug_assert_eq!(one_final, F::one(), "all-ones MLE evaluates to 1");
    (sum, EvalClaim { point, value: f_final }, proof)
}


// ---------------------------------------------------------------------------
// 3. Two-point batching: claims f(p1)=y1, f(p2)=y2 → one claim f(p3)=y3.
// ---------------------------------------------------------------------------


/// Fuse two evaluation claims on one virtual poly `f` (at different points) into
/// a single claim, via a sum-check of `w·f` where `w = eq(p1) + α·eq(p2)` and
/// the target is `y1 + α·y2` for a transcript-drawn α (Schwartz–Zippel over α
/// pins both claims).
pub fn prove_batch_two<F: PrimeField>(
    f: &[F],
    n_vars: usize,
    p1: &[F],
    y1: F,
    p2: &[F],
    y2: F,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, BatchTwoProof<F>) {
    let alpha: F = transcript.challenge_field_element();
    let eq1 = eq_weights(p1);
    let eq2 = eq_weights(p2);
    let w: Vec<F> = (0..1usize << n_vars).map(|x| eq1[x] + alpha * eq2[x]).collect();
    let (sum, sumcheck, p3, w_final, f_final) =
        sumcheck::prove(&mle(n_vars, w), &mle(n_vars, f.to_vec()), transcript);
    debug_assert_eq!(sum, y1 + alpha * y2, "batch target");
    let _ = w_final;
    (EvalClaim { point: p3, value: f_final }, BatchTwoProof { sumcheck, f_final })
}


/// Fuse N eval-claims on one virtual poly into a single claim, via a sum-check
/// of `w·f` with `w = Σ_i αⁱ·eq(pᵢ)` and target `Σ_i αⁱ·yᵢ` for a transcript α.
/// (`batch_two` specialized to 2; used for residual/branch fan-in.)
pub fn prove_batch_n<F: PrimeField>(
    f: &[F],
    n_vars: usize,
    claims: &[EvalClaim<F>],
    transcript: &mut Transcript,
) -> (EvalClaim<F>, BatchTwoProof<F>) {
    assert!(!claims.is_empty());
    let alpha: F = transcript.challenge_field_element();
    let eqs: Vec<Vec<F>> = claims.iter().map(|c| eq_weights(&c.point)).collect();
    let mut w = vec![F::zero(); 1usize << n_vars];
    let mut power = F::one();
    let mut target = F::zero();
    for (c, eq) in claims.iter().zip(&eqs) {
        for (wj, &ej) in w.iter_mut().zip(eq) {
            *wj += power * ej;
        }
        target += power * c.value;
        power *= alpha;
    }
    let (sum, sumcheck, p, _w_final, f_final) = sumcheck::prove(&mle(n_vars, w), &mle(n_vars, f.to_vec()), transcript);
    debug_assert_eq!(sum, target, "batch_n target");
    (EvalClaim { point: p, value: f_final }, BatchTwoProof { sumcheck, f_final })
}


// ---------------------------------------------------------------------------
// 3b. THE CANONICAL ATTENTION EXPONENTIAL, FIELD-GENERIC.
//
// The exp lookup table below is prover-supplied — it ships with the proof and
// the verifier is handed it as an argument. Nothing else in the softmax
// reduction pins its CONTENT (see `verify_softmax_chained`), so the verifier has
// to recompute the exponential itself. `stark::layer_ext::canonical_attn_exp` is
// the same recomputation, hard-typed to Goldilocks; this spine is generic over
// `F: PrimeField` and is instantiated at BOTH Goldilocks and BN254 (see this
// module's and `stark::block`'s tests), so it needs a generic one.
//
// Semantics = `stark::layer_ext`'s, verbatim: `exp(scaled − max)` at fixed point,
// via the public digit tables (`WideExpTables::exp_fixed_from_digits`, the same
// integer rescale chain `wide_exp`/`resident::attn::sound` use). The max shift is
// what keeps it in range; it cancels in `P = exp/Σexp`, which is why an
// arbitrary-but-fixed output scale is sound. `attn_exp_matches_stark_layer_ext`
// pins the two implementations to each other so they cannot drift — this repo
// has been bitten three times in one day by a fix that did not reach its twin.
// ---------------------------------------------------------------------------

/// Bits per digit of the canonical exponential's digit tables.
pub const ATTN_EXP_DIGIT_BITS: u32 = 8;
/// Digit positions (`DIGIT_BITS·NUM_DIGITS` must cover any in-budget delta).
pub const ATTN_EXP_NUM_DIGITS: u32 = 8;
/// Fixed-point scale of the canonical exp OUTPUTS. Arbitrary but public: a
/// common factor on every exp cancels against the `Σexp` denominator — but NOT
/// arbitrary against the softmax requant's `D`-proportional uniqueness cap,
/// which is what fixes it at 20. RE-EXPORTED from [`crate::attention`] rather
/// than copied: this constant existed here at 20 and at `AttentionConfig` at 30
/// for months, and the resident chain (which derives from `AttentionConfig`)
/// walked into the cap on the real checkpoint. One definition, three paths.
pub use crate::attention::ATTN_EXP_OUT_FRAC_BITS;
crate::field_bound! {
    /// Magnitude budget for a delta `max − scaled`.
    ///
    /// `max_admitted_fraction` 0.51 is the HONEST number and not a slackening:
    /// 62 is the widest bound Goldilocks can enforce, so this admits ~half the
    /// field on its own. The `const _` below records that with magnitudes capped
    /// at 2^54 a delta can never reach 2^62, so this budget is unreachable —
    /// which is also why no mutant of it dies. See GATE_DISCIPLINE.md §1 and §9:
    /// it is kept so the two twins stay diff-identical, and the generated gate
    /// now states its weakness in machine-checked form.
    name: attn_exp_max_delta,
    bits: 62,
    fields: [crate::goldilocks::Goldilocks],
    max_admitted_fraction: 0.51,
    const_bits_ident: ATTN_EXP_MAX_DELTA_BITS,
    predicate_ident: attn_exp_max_delta_admits,
    test_mod_ident: attn_exp_max_delta_field_bound,
}

crate::field_bound! {
    /// Magnitude budget when decoding a scaled score as an exact dyadic.
    ///
    /// 54 admits `2·2^54/p ≈ 2^-9` of the field per candidate scale, which is the
    /// ~1-in-512 figure the module note above derives by hand; across the
    /// 49-scale scan ~10% of arbitrary elements decode to something. That is a
    /// FIDELITY weakness on this instantiation, not a soundness one (the exp
    /// table is a deterministic public function of the gathered vector), and the
    /// generated fraction gate is what keeps the number honest if 54 ever moves.
    name: attn_exp_mag,
    bits: 54,
    fields: [crate::goldilocks::Goldilocks],
    max_admitted_fraction: 0.002,
    const_bits_ident: ATTN_EXP_MAG_BITS,
    predicate_ident: attn_exp_mag_admits,
    test_mod_ident: attn_exp_mag_field_bound,
}
/// Cap on the fractional-scale scan.
const ATTN_EXP_MAX_FRAC: u32 = 48;

// FIELD-SWAP CLASS, stated precisely rather than waved at.
//
// `wide::decompose_exact_dyadic` documents its own trap: its range tests are
// u64-shaped, so at `max_magnitude_bits >= 64` it is a TOTAL predicate over
// Goldilocks (`p = 2^64 − 2^32 + 1`, every element single-limb) while staying a
// real test over BN254. Both budgets here are strictly under 64, asserted at
// COMPILE time so raising either to 64 breaks the build instead of silently
// turning `canonical_attn_exp` into "accept anything" on the Goldilocks
// instantiation.
//
// What that buys, and what it does not — the honest split, pinned by
// `canonical_exp_budget_aliases_over_a_64_bit_field`:
//   * SOUNDNESS (holds at both sizes, and is what the forgery gates exercise):
//     `canonical_attn_exp` is a deterministic PUBLIC function of the gathered
//     vector, so the exp table is derived, not chosen. Nothing here depends on
//     the budget being tight.
//   * FIDELITY (genuine over BN254, weak over Goldilocks): "magnitude < 2^54 at
//     a common scale" does not exclude much in a 64-bit field, where `2^58` is
//     literally equal to the in-budget dyadic `(2^32 − 1)·2^-6` and the scan
//     finds that reading. Roughly 1 element in 512 reads as in-budget per
//     candidate scale, so ~10% of arbitrary elements decode to SOMETHING across
//     the 49-scale scan. Tying a field element to "the score the model computed"
//     is therefore a witness-generation property on this instantiation, not a
//     verifier-enforced one — same class as the derived-rather-than-declared
//     fixed-point scale below.
// `< 64` permits the vacuous 63 — `decompose_exact_dyadic` returns the CENTERED
// representative, so over Goldilocks the magnitude caps at `2^63 − 2^31` by
// construction and 62 is the first width that can reject. (The `< 64` form was
// OFF BY ONE, on the guard whose whole job is catching off-by-one vacuity.)
// These two constants happen to be safe today (54 and 62); the ASSERTION was
// not, and would not have caught a bump to 63. That is exactly how T4 shipped.
// Stated against `wide::CONST_EFFECTIVE_MAGNITUDE_BOUND` rather than a literal,
// so a field swap moves ONE place.
const _: () = assert!(
    ATTN_EXP_MAG_BITS <= crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND,
    "a magnitude budget above 62 cannot reject anything over Goldilocks"
);
const _: () = assert!(
    ATTN_EXP_MAX_DELTA_BITS <= crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND,
    "a delta budget above 62 cannot reject anything over Goldilocks"
);
const _: () = assert!(ATTN_EXP_DIGIT_BITS * ATTN_EXP_NUM_DIGITS >= ATTN_EXP_MAX_DELTA_BITS);
// BELT AND BRACES, said out loud: with magnitudes capped at 2^54 a delta can
// never reach 2^62, so the `ATTN_EXP_MAX_DELTA_BITS` check in
// `canonical_attn_exp_ints` is unreachable and kills no mutant. It is inherited
// verbatim from `stark::layer_ext` and kept only so the two twins stay
// diff-identical; the load-bearing budget is the magnitude one.
const _: () = assert!(ATTN_EXP_MAG_BITS + 1 <= ATTN_EXP_MAX_DELTA_BITS);

/// The coarsest fixed-point scale at which EVERY value is an exact dyadic of
/// magnitude `< 2^ATTN_EXP_MAG_BITS`, or `None` if there is no such scale
/// `≤ ATTN_EXP_MAX_FRAC`. Deterministic and public: it reads only the values.
///
/// Field-generic twin of `stark::layer_ext::scaled_frac`; read the cap↔form note
/// there. In short: a per-element scan behind a probe at the running `best`
/// accepts an `f` that was never checked against the elements already consumed,
/// and at this cap that is not a remote coin flip but a SYSTEMATIC failure —
/// a small-mantissa dyadic `m·2^-k` has canonical representative ≈ `m·p/2^k`,
/// which slips under `2^54` for small `m`, so the first few scores are skipped at
/// `best = 0` and a later score then sets a scale they do not satisfy. Measured
/// on `attn_exp_matches_stark_layer_ext`'s own fixture: scores at frac 13 with
/// mantissas `[-3,-3,-3,-3,2,2,900,-900]` returned frac 11, at which the `-3`s no
/// longer decode — so `canonical_attn_exp` returned `None` for a perfectly good
/// score vector. The `.all()` conjunction returns 13.
fn scaled_frac<F: PrimeField>(v: &[F]) -> Option<u32> {
    (0..=ATTN_EXP_MAX_FRAC)
        .find(|&f| v.iter().all(|x| crate::wide::decompose_exact_dyadic::<F>(*x, f, ATTN_EXP_MAG_BITS).is_some()))
}

/// The canonical UNNORMALIZED softmax numerators of a (masked) scaled-score
/// vector, as fixed-point integers at `ATTN_EXP_OUT_FRAC_BITS`:
/// `exp_j = round(exp(scaled_j − max_i scaled_i)·2^out_frac)`, computed by the
/// public digit-table chain. `None` if the scores are not exact dyadics of
/// bounded magnitude at a common scale, or if a delta exceeds the budget — both
/// of which make the exponential undefined rather than merely large.
///
/// Field-generic twin of `stark::layer_ext::canonical_attn_exp_ints`.
pub fn canonical_attn_exp_ints<F: PrimeField>(scaled: &[F]) -> Option<Vec<u64>> {
    if scaled.is_empty() {
        return None;
    }
    // Decode every score to the signed INTEGER it denotes at the common scale.
    // (Field elements cannot be compared directly: a fractional dyadic like
    // 3·2^-9 is a modular inverse, nowhere near the centered small values.)
    let frac = scaled_frac(scaled)?;
    let mut ints = Vec::with_capacity(scaled.len());
    for &v in scaled {
        let (sign, mag) = crate::wide::decompose_exact_dyadic::<F>(v, frac, ATTN_EXP_MAG_BITS)?;
        ints.push(if sign { -(mag as i128) } else { mag as i128 });
    }
    let s_max = *ints.iter().max().expect("non-empty");
    let cfg = crate::wide_exp::WideExpConfig {
        digit_bits: ATTN_EXP_DIGIT_BITS,
        num_digits: ATTN_EXP_NUM_DIGITS,
        frac_bits: frac,
        out_frac_bits: ATTN_EXP_OUT_FRAC_BITS,
    };
    let tables = crate::wide_exp::WideExpTables::<F>::new(cfg);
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

/// [`canonical_attn_exp_ints`] embedded in the field — the exp vector this
/// spine's lookup table MUST produce.
pub fn canonical_attn_exp<F: PrimeField>(scaled: &[F]) -> Option<Vec<F>> {
    Some(canonical_attn_exp_ints::<F>(scaled)?.into_iter().map(F::from).collect())
}

/// The softmax lookup table a prover on this spine must ship for a given
/// (masked) scaled-score vector: the deduped inputs with their CANONICAL exp
/// outputs. Also returns the per-key exp vector and `Σexp`, so a witness builder
/// cannot accidentally derive them from anything else.
///
/// Field-generic twin of `stark::layer_ext::canonical_attn_exp_table`.
pub fn canonical_attn_exp_table<F: PrimeField>(scaled: &[F]) -> Option<(Table<F>, Vec<u64>, u128)> {
    let exp = canonical_attn_exp_ints::<F>(scaled)?;
    let mut order: Vec<usize> = (0..scaled.len()).collect();
    order.sort_by(|&a, &b| scaled[a].into_bigint().cmp(&scaled[b].into_bigint()));
    let (mut inputs, mut outputs) = (Vec::<F>::new(), Vec::<F>::new());
    for &i in &order {
        if inputs.last() != Some(&scaled[i]) {
            inputs.push(scaled[i]);
            outputs.push(F::from(exp[i]));
        }
    }
    let sum = exp.iter().map(|&e| e as u128).sum();
    Some((Table { inputs, outputs }, exp, sum))
}

// ---------------------------------------------------------------------------
// 4. Commit-nothing softmax: p_claim → scores_claim.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SoftmaxChainedProof<F: PrimeField> {
    pub r: F,
    pub sum: F,
    pub sum_proof: SumcheckProof<F>,
    pub batch: BatchTwoProof<F>,
    pub lookup: ChainedLookupProof,
}

/// Absorb a prover-supplied lookup table into the transcript.
///
/// The table ships WITH the proof and nothing else puts it in the transcript,
/// so without this every challenge squeezed downstream — including the lookup's
/// own post-reveal point `ρ` (`lookup::post_reveal_lookup_point_generic`) — is
/// known to the prover BEFORE it has to fix the table. `ρ` then pins only
/// `eval(gathered, ρ)`, one field equation the prover can go back and solve by
/// editing `table.inputs` (the gathered vector is `inputs[perm[·]]`, and `perm`
/// being absorbed does not pin the VALUES it indexes). Absorbing the table makes
/// the gathered vector, and hence the exponential [`verify_softmax_chained`]
/// recomputes from it, non-adaptive.
///
/// Honest accounting: this is the adaptive-prover half of the argument and no
/// gate in this repo executes it (it needs the same short-vector search as
/// `lookup::chained_lookup_output_forgery_is_executable`, over a different
/// unknown), and removing it kills NO test. Same finding as its `stark::attn::ext`
/// twin. The element-wise canonical recompute is what kills the executed
/// forgery; this is kept because the recompute is a statement about `gathered`,
/// and this is what makes `gathered` a fixed object at the time `ρ` is drawn.
fn absorb_table<F: PrimeField>(transcript: &mut Transcript, table: &Table<F>) {
    transcript.absorb_field_elements(&table.inputs);
    transcript.absorb_field_elements(&table.outputs);
}

/// Reduce a claim on the normalized weights P (over the key axis) to a claim on
/// the RAW scores. `exp_evals`/`scaled_scores_evals` are virtual witness;
/// `table` maps scaled_score→exp; `r`=1/Σexp and `sum`=Σexp are revealed.
/// `half_dim_log2` = ½·n_dim (the 1/√d exponent).
pub fn prove_softmax_chained<F: PrimeField>(
    exp_evals: &[F],
    scaled_scores_evals: &[F],
    table: &Table<F>,
    n_s: usize,
    half_dim_log2: u32,
    r: F,
    sum: F,
    p_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, SoftmaxChainedProof<F>) {
    transcript.absorb_field_elements(&[r, sum]);
    absorb_table(transcript, table);
    // P = r·exp  ⇒  exp(ρ_P) = P(ρ_P)·(1/r) = P(ρ_P)·sum   (since r·sum = 1).
    let exp1_val = p_claim.value * sum;
    // Bind Σexp = sum, reducing to a second claim on exp.
    let (sum_chk, exp2_claim, sum_proof) = prove_sum_virtual(exp_evals, n_s, transcript);
    debug_assert_eq!(sum_chk, sum, "revealed sum must match the sum-check");
    // Fuse the two exp claims into one.
    let (exp3_claim, batch) =
        prove_batch_two(exp_evals, n_s, &p_claim.point, exp1_val, &exp2_claim.point, exp2_claim.value, transcript);
    // exp = table[scaled_score]  ⇒  claim on scaled scores.
    let (scaled_claim, lookup) =
        lookup::prove_chained(scaled_scores_evals, exp_evals, table, n_s, &exp3_claim, transcript);
    // scaled = raw · 2^-half_dim  ⇒  raw(ρ) = scaled(ρ) · 2^half_dim.
    let raw_claim =
        EvalClaim { point: scaled_claim.point, value: scaled_claim.value * pow2::<F>(half_dim_log2 as i32) };
    (raw_claim, SoftmaxChainedProof { r, sum, sum_proof, batch, lookup })
}

/// Verifier for `prove_softmax_chained`.
///
/// # The exp table is BOUND to the exponential here
///
/// `table` is prover-supplied (it ships with the proof; see this module's
/// header) and every other check in this routine is satisfied by WHATEVER table
/// it is: the `Σexp` sum-check and the two-point batch run against the exp
/// vector the table produced, the reciprocal identity `r·Σexp = 1` is a
/// statement about two revealed scalars, and the chained lookup recomputes both
/// of its vectors from the table itself. So before the recompute below a prover
/// simply CHOSE the attention weights. Executed 2026-07-27 (gates
/// `attention_inner_exp_table_must_be_the_exponential_{goldilocks,bn254}`): a
/// table putting all the mass on the LOWEST-scoring key — an inverted softmax,
/// with `exp`, `Σexp`, `r`, `P` and the output `O` all rebuilt from it — was
/// ACCEPTED at BOTH field sizes, with the three anchor claims still landing on
/// the true committed q/Kᵀ/V. Base-field sibling of the `stark::attn::ext` and
/// `stark::layer_ext` forgeries closed by `canonical_attn_exp`.
///
/// The tie is the same one: `perm` is revealed, so the lookup INPUT vector
/// `scaled_j = table.inputs[perm[j]]` is fully determined in the verifier's
/// view, and it is exactly the vector whose claim chains onward to the committed
/// Kᵀ/Q. Recompute the canonical exponential OF THAT VECTOR and require the
/// gathered outputs to be it, element-wise. Only the rows `perm` uses are
/// constrained — unused rows can never enter a claim — and the max shift is
/// taken over the same gathered vector, which is what makes the result a
/// function of the scores alone.
///
/// The POST-REVEAL POINT the other half of the fix needs is already in place:
/// `lookup::verify_chained` emits its values-claim at
/// `post_reveal_lookup_point_generic`, squeezed after `perm` and the incoming
/// exp-claim are absorbed, and this routine consumes that claim directly.
/// [`absorb_table`] above closes the remaining adaptivity: the table is now
/// fixed before that point exists.
///
/// Still NOT bound, and unchanged by this: the digit tables
/// (`wide_exp::WideExpTables`) are trusted public data; the fixed-point scale is
/// derived from the gathered scores ([`scaled_frac`]) rather than declared, so a
/// coarser-than-true scale is reproduced identically by both sides instead of
/// rejected; and on a 64-bit instantiation the magnitude budget barely
/// constrains which real number a score element denotes (see section 3b and
/// `canonical_exp_budget_aliases_over_a_64_bit_field`). All three are fidelity
/// items, not forgeries: each is a deterministic public function of the gathered
/// vector, so the prover cannot steer any of them once that vector is pinned.
pub fn verify_softmax_chained<F: PrimeField>(
    table: &Table<F>,
    n_s: usize,
    half_dim_log2: u32,
    p_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &SoftmaxChainedProof<F>,
) -> Option<EvalClaim<F>> {
    transcript.absorb_field_elements(&[proof.r, proof.sum]);
    absorb_table(transcript, table);
    if proof.r * proof.sum != F::one() {
        return None; // reciprocal identity
    }
    let exp1_val = p_claim.value * proof.sum;
    let exp2_claim = verify_sum_virtual(proof.sum, n_s, transcript, &proof.sum_proof)?;
    let exp3_claim =
        verify_batch_two(n_s, &p_claim.point, exp1_val, &exp2_claim.point, exp2_claim.value, transcript, &proof.batch)?;
    let scaled_claim = lookup::verify_chained(&exp3_claim, table, n_s, transcript, &proof.lookup).ok()?;
    // BIND THE EXP TABLE TO THE EXPONENTIAL (see the doc above). `get` rather
    // than indexing keeps this independent of the perm range-check inside the
    // lookup verifier.
    let gathered: Vec<F> =
        proof.lookup.perm.iter().map(|&p| table.inputs.get(p).copied()).collect::<Option<Vec<F>>>()?;
    let want = canonical_attn_exp(&gathered)?;
    for (j, &p) in proof.lookup.perm.iter().enumerate() {
        if *table.outputs.get(p)? != want[j] {
            return None;
        }
    }
    let raw_claim =
        EvalClaim { point: scaled_claim.point, value: scaled_claim.value * pow2::<F>(half_dim_log2 as i32) };
    Some(raw_claim)
}

// ---------------------------------------------------------------------------
// 5. The full inner spine: o_claim → (q, kᵀ, v) claims.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct AttnInnerProof<F: PrimeField> {
    pub av: MatmulVirtualProof<F>,
    pub softmax: SoftmaxChainedProof<F>,
    pub qk: MatmulVirtualProof<F>,
}

/// All the (virtual) witness the inner spine consumes. `q`/`kt`/`v` are the
/// block anchors (`kt` = Kᵀ, shape d×S); `p` = exp·r (the normalized weights,
/// shape 1×S); `exp`/`scaled_scores` are the softmax internals.
pub struct AttnInnerWitness<'a, F: PrimeField> {
    pub q: &'a Matrix<F>,
    pub kt: &'a Matrix<F>,
    pub v: &'a Matrix<F>,
    pub p: &'a Matrix<F>,
    pub exp_evals: &'a [F],
    pub scaled_scores_evals: &'a [F],
    pub r: F,
    pub sum: F,
}

/// Prover: reduce a claim on O to claims on Q, Kᵀ, V. PCS-free — the caller
/// checks the three returned claims against the committed anchors.
pub fn prove_attention_inner<F: PrimeField>(
    wit: &AttnInnerWitness<'_, F>,
    table: &Table<F>,
    n_dim_vars: usize,
    n_s_vars: usize,
    half_dim_log2: u32,
    o_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> ((EvalClaim<F>, EvalClaim<F>, EvalClaim<F>), AttnInnerProof<F>) {
    // O = P · V  (A=P 1×S, B=V S×d).
    let (p_claim, v_claim, av) = prove_matmul_virtual(wit.p, wit.v, o_claim, transcript);
    // softmax: P claim → raw scores claim (over S).
    let (scores_claim, softmax) = prove_softmax_chained(
        wit.exp_evals, wit.scaled_scores_evals, table, n_s_vars, half_dim_log2, wit.r, wit.sum, &p_claim, transcript,
    );
    // scores = Q · Kᵀ  (A=Q 1×d, B=Kᵀ d×S).
    let (q_claim, kt_claim, qk) = prove_matmul_virtual(wit.q, wit.kt, &scores_claim, transcript);
    let _ = n_dim_vars;
    ((q_claim, kt_claim, v_claim), AttnInnerProof { av, softmax, qk })
}

/// Verifier: mirror the walk, returning the (q, kᵀ, v) claims for the caller to
/// check against the committed anchors.
pub fn verify_attention_inner<F: PrimeField>(
    table: &Table<F>,
    n_dim_vars: usize,
    n_s_vars: usize,
    half_dim_log2: u32,
    o_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &AttnInnerProof<F>,
) -> Option<(EvalClaim<F>, EvalClaim<F>, EvalClaim<F>)> {
    // O = P · V: a_rows(P)=1 → 0 row vars; k=S; b_cols(V)=d.
    let (p_claim, v_claim) = verify_matmul_virtual(0, n_s_vars, n_dim_vars, o_claim, transcript, &proof.av)?;
    let scores_claim = verify_softmax_chained(table, n_s_vars, half_dim_log2, &p_claim, transcript, &proof.softmax)?;
    // scores = Q · Kᵀ: a_rows(Q)=1 → 0; k=d; b_cols(Kᵀ)=S.
    let (q_claim, kt_claim) = verify_matmul_virtual(0, n_dim_vars, n_s_vars, &scores_claim, transcript, &proof.qk)?;
    Some((q_claim, kt_claim, v_claim))
}

#[cfg(test)]
mod tests;
