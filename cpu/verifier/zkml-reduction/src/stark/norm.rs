//! **`stark::norm`'s VERIFIER half** — TCB_SPLIT_MAP.md §5.2 step 3.
//!
//! All seven `verify_*` (`verify_sumsq_virtual`, `verify_rmsnorm_chained`,
//! `verify_rope_chained`, and the four `_ext` twins) plus the statement type
//! `RmsNormParams` and the proof records their signatures name.
//!
//! This is the module the rest of stratum 1 was waiting on.
//! `verify_rmsnorm_matrix_chained_ext` alone is an out-edge of ~24 `verify_*`
//! across the four `stark_*_backward_ext` / `_faithful_ext` files, and its own
//! only unresolved out-edge was `reduce::check_rsqrt_approx`, which crossed in
//! the previous commit as [`crate::rsqrt`].
//!
//! # The impl-block tax is NOT zero here, and this is the first family since
//! # `LigeroPcs` where it is not
//!
//! `RmsNormParams` is a TYPE WITH METHODS, not a plain proof record, so §8.2's
//! measurement does not apply to it. Its inherent impl mixes both sides:
//! `ms_frac` / `encode` / `absorb` are `S`, `s_mag_bits` / `check_rsqrt_at` /
//! `check_bound_to` / `check_geometry_bound_to` are `V` — and
//! `prove_rsqrt_at` is `P`, because it calls `reduce::prove_rsqrt_approx`,
//! which deliberately did not cross. So that ONE method is respelled as
//! `zkml_proto::stark::norm::RmsNormProve`. MEASURED: 44 call sites in 16
//! files, against `MultilinearPcsProve`'s 25 files.
//!
//! Bodies are unedited.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks, Goldilocks2};
use crate::matmul::{EvalClaim, Matrix};
use crate::stark::attn::base::{verify_batch_two, verify_matmul_public_b, BatchTwoProof, MatmulPublicBProof};
use crate::stark::attn::ext::{
    verify_batch_two_ext, verify_matmul_public_b_ext, BatchTwoProofExt, MatmulPublicBProofExt,
};
use crate::sumcheck::{self, SumcheckProof};
use crate::sumcheck_ext::{self, eval_ext_mle, Sumcheck3ExtProof, SumcheckExtProof};
use crate::transcript::Transcript;
use crate::wide;
use ark_ff::Field as _;
use ark_ff::PrimeField;

type Bn = Goldilocks;
type En = Goldilocks2;

// ---------------------------------------------------------------------------
// Sum of squares, commit-nothing: Σ_x f(x)² = S, reduced to a claim on f.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SumsqProof<F: PrimeField> {
    pub sumcheck: SumcheckProof<F>,
    /// f(point) revealed: the sum-check only binds f(point)², so the prover
    /// discloses the root; its sign is pinned by the upstream binding of the
    /// returned claim.
    pub f_final: F,
}

/// Verifier: checks the sum-check reduces to `f_final²` and returns `f(point) =
/// f_final`.
pub fn verify_sumsq_virtual<F: PrimeField>(
    claimed_sum: F,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &SumsqProof<F>,
) -> Option<EvalClaim<F>> {
    let (point, expected) = sumcheck::verify(claimed_sum, n_vars, &proof.sumcheck, transcript).ok()?;
    if expected != proof.f_final * proof.f_final {
        return None;
    }
    Some(EvalClaim { point, value: proof.f_final })
}

// ---------------------------------------------------------------------------
// RMSNorm, commit-nothing: y_claim → x_claim.
// ---------------------------------------------------------------------------

/// Public per-row RMSNorm parameters (all public/revealed).
#[derive(Clone, Copy, Debug)]
pub struct RmsNormParams {
    pub n_col: usize,       // log2 row width
    pub in_frac: u32,       // input entries' frac bits
    pub r_frac: u32,        // rsqrt approximation frac bits
    pub eps_magnitude: u64, // eps integer at ms_frac = 2*in_frac + n_col
    pub accuracy_bits: u32, // rsqrt relative-accuracy bound
}

/// How much room over the declared fixed-point scale the integer mean-square is
/// allowed, i.e. the analytic statement `mean(x²) + eps < 2^HEADROOM`.
///
/// `s_mag ≈ s_real·2^ms_frac`, so `s_mag < 2^(ms_frac + HEADROOM)` IS the bound
/// "the mean-square of the buffer being normalized is under `2^13`" (RMS < 90).
///
/// # Why 13, and why this constant is load-bearing
///
/// The value is pinned from the top by real Llama-3.2-1B: its `final_norm` runs
/// at `in_frac = 19`, `n_col = 11`, so `ms_frac = 49`, and clause (2a) requires
/// `ms_frac + HEADROOM` to be a width Goldilocks can still enforce (`<= 62`).
/// `49 + 13 = 62` exactly. Raising it to 14 would reject the real checkpoint;
/// lowering it costs dynamic range for no soundness gain at that site.
///
/// From the bottom it is pinned by the ATTACK. MEASURED (`REDTEAM_SWEEP_TWINS.md`
/// §T1, probe P4): a lying prover forges a whole 16-row site's row scales on top
/// of a TRUE, sum-check-bound `sum_sq` by re-declaring `in_frac = 36` against a
/// true `9`, which needs `ms_frac = 77`. Under the fail-closed guard that
/// statement is refused before a single row is decoded. **Clamping the bound to
/// the field ceiling instead of failing closed does NOT close it** — measured,
/// the same forgery still went through at 62, because 62 is one bit under
/// `(p−1)/2` and therefore a coin flip per row, not a bound. That is the
/// concrete form of the repo law that a tightened-but-still-field-domain check
/// can stay vacuous.
pub const MEAN_SQUARE_HEADROOM_BITS: u32 = 13;

impl RmsNormParams {

    /// **The TOTAL screen on a prover-supplied `RmsNormParams`.** Cheap, no
    /// allocation, no shift, no `pow2` — so it can run as the FIRST statement of
    /// anything that takes this struct off the wire, which is the rule
    /// `archive:verifier-boundary` §5.6 leaves behind and the same shape
    /// [`crate::wide_exp::WideExpConfig::is_admissible`] already has.
    ///
    /// Three fields of this struct are spent on arithmetic that ASSERTS, and
    /// nothing bounded them (§5.6 rows 3, 4 and 5 — one class, three sites):
    ///
    /// * `n_col` — `1usize << n_col` (debug panic at 64) and
    ///   `wide::pow2(-(n_col as i32))` (**release** panic at 1024) both run
    ///   before the arity pin that was supposed to constrain it, and
    ///   `n_row_vars + n_col` can wrap a `usize`. Bounded by
    ///   [`MAX_LOG2_DIM`] — `n_col` IS a `log2` dimension (the row width), the
    ///   same quantity that ceiling was introduced for.
    /// * `r_frac` — `wide::fixed_point_to_field(_, _, r_frac)` is
    ///   `pow2(-(r_frac as i32))`, so `r_frac >= 1024` is a **release** panic
    ///   inside `resident::head::backward_sound::certified_rf`.
    /// * `in_frac` — reaches `pow2` through [`Self::ms_frac`], and `2*in_frac`
    ///   is computed in `u32`.
    ///
    /// `accuracy_bits` needs no clause: [`crate::rsqrt::check_rsqrt_approx`] is
    /// already total over it (clause 4a is a floor, clause 3 a ceiling), and
    /// `2*r_frac + ms_frac` cannot wrap once both are `<= FRAC_DOMAIN_MAX`.
    ///
    /// ORDER IS LOAD-BEARING. `ms_frac()` is only evaluated after the `in_frac`
    /// and `n_col` clauses have passed, by `&&` short-circuit — otherwise the
    /// screen's own `2 * self.in_frac` would be the overflow it exists to stop.
    pub fn is_admissible(&self) -> bool {
        self.n_col <= zkml_verifier::model_statement::MAX_LOG2_DIM
            && self.in_frac <= crate::resident::reduce::FRAC_DOMAIN_MAX
            && self.r_frac <= crate::resident::reduce::FRAC_DOMAIN_MAX
            && self.ms_frac() <= crate::resident::reduce::FRAC_DOMAIN_MAX
    }

    pub fn ms_frac(&self) -> u32 {
        2 * self.in_frac + self.n_col as u32
    }

    /// The analytic bound clause (2) of [`crate::rsqrt::check_rsqrt_approx`]
    /// discharges the integer mean-square against.
    ///
    /// **It is deliberately NOT clamped to what `F` can enforce.** A statement
    /// whose `ms_frac` is so large that `ms_frac + HEADROOM` outruns the field is
    /// a statement whose honest integer mean-square could not fit in the field
    /// either, so clause (2a) must REFUSE it rather than silently fall back to
    /// the widest effective width — measured, that fallback still admits the
    /// whole-site forgery (see [`MEAN_SQUARE_HEADROOM_BITS`]).
    ///
    /// This is what makes clause (2) wrap-free rather than statistical: with
    /// `ms_frac + H <= 62` and the decoded `s_mag < 2^(ms_frac + H)`, the honest
    /// integer `s_real·2^ms_frac` is below `2^62 < p`, so it cannot have wrapped
    /// and the decode is the value the statement denotes. The remaining freedom —
    /// over-declaring `in_frac` WITHIN the admissible range — provably does not
    /// move the certified `r`, because with no wrap the decode scales exactly
    /// with `ms_frac`.
    ///
    /// Never call `check_rsqrt_approx` with a hand-written width from an
    /// `RmsNormParams` site: the whole point of T1 is that a literal survives a
    /// field swap and a derived bound does not.
    pub fn s_mag_bits<F: PrimeField>(&self) -> u32 {
        let _ = wide::effective_magnitude_bound_ceiling::<F>(); // documents the F dependence
        self.ms_frac().saturating_add(MEAN_SQUARE_HEADROOM_BITS)
    }

    /// [`Self::s_mag_bits`] SOLVED FOR `in_frac`: the widest frac a buffer of
    /// `2^n_col` columns may carry and still be a statement clause (2a) admits.
    ///
    /// # Why this needs to exist, and what it cost not to have it
    ///
    /// Clause (2a) is a refusal, and until now it was the *only* way to learn the
    /// budget: a harness discovered its input was too fine by panicking inside the
    /// prover, at whichever site happened to be first, with a message about an
    /// rsqrt certificate. `examples/stark_train_model_bench` sat dead for eleven
    /// days behind exactly that (`TRAIN_BENCH_REVIVED.md`), and the published
    /// diagnosis blamed the wrong RMSNorm site, because the panic names the
    /// certificate and not the ceiling it missed.
    ///
    /// A producer that can ask the question up front can meet it up front — by
    /// stating its input on the coarser grid ([`crate::scale::coarsen_to_frac`]),
    /// which is a change to the MODEL and therefore the harness's own call to
    /// make. Nothing here relaxes anything: `max_in_frac` is derived from the same
    /// [`MEAN_SQUARE_HEADROOM_BITS`] and the same field ceiling that
    /// `s_mag_bits` is checked against, and
    /// `RmsNormParams { in_frac: max_in_frac::<F>(n) }.s_mag_bits::<F>()` is by
    /// construction the largest value `wide::magnitude_bound_is_effective` still
    /// accepts.
    ///
    /// At Goldilocks and `d_model = 2048` (`n_col = 11`) this is
    /// `(62 − 13 − 11) / 2 = 19`.
    pub fn max_in_frac<F: PrimeField>(n_col: usize) -> u32 {
        wide::effective_magnitude_bound_ceiling::<F>()
            .saturating_sub(MEAN_SQUARE_HEADROOM_BITS)
            .saturating_sub(n_col as u32)
            / 2
    }


    /// The non-panicking probe form of [`Self::prove_rsqrt_at`], for the callers
    /// that SEARCH for a workable `r_frac`.
    pub fn check_rsqrt_at<F: PrimeField>(&self, s: F, r_magnitude: u64, ms_frac: u32) -> bool {
        debug_assert_eq!(ms_frac, self.ms_frac(), "caller's ms_frac disagrees with the statement's");
        crate::rsqrt::check_rsqrt_approx(
            s, r_magnitude, self.r_frac, ms_frac, self.accuracy_bits, self.s_mag_bits::<F>(),
        )
    }


    /// Absorb every field of the statement under a tagged, length-framed domain
    /// separator, BEFORE the first challenge derived from it.
    ///
    /// # Why this exists
    ///
    /// `RmsNormParams` was an UNBOUND PUBLIC PARAMETER: exhaustively grepped, no
    /// absorb site anywhere in the repo took `in_frac` / `r_frac` /
    /// `eps_magnitude` / `accuracy_bits`, and no verifier recomputed them. Five
    /// holes of exactly this shape were closed in two weeks (`WideExpConfig`,
    /// cast `frac_bits`, `AttnPublic`, `LayerLeafFracs`, and the RMSNorm row-scale
    /// VECTOR under `ROWSCALE_TAG`) — and the parameters that DERIVE that vector
    /// were missed by all five. `stark::norm` absorbs `sum_sq` and the derived
    /// `r_field`, which is not a binding on `r_frac`: each side computes
    /// `r_field` from its own copy, so the absorb records that they agree, which
    /// is the premise and not the conclusion.
    ///
    /// Absorption is the WEAKER half. Where the verifier holds the frac of the
    /// buffer being normalized it must use [`Self::check_bound_to`] instead, and
    /// derive `in_frac` by EQUALITY — under-declaring is the attack, so
    /// "declared ≤ analytic" is the wrong direction on its own.
    pub fn absorb(&self, transcript: &mut Transcript) {
        transcript.absorb_bytes(RMSNORM_PARAMS_TAG);
        transcript.absorb_u64s(&self.encode());
    }

    /// The canonical, length-framed word encoding [`Self::absorb`] commits to.
    /// The leading length keeps two different `RmsNormParams` *lists* from
    /// serialising the same way (see [`absorb_rms_params_list`]).
    pub fn encode(&self) -> [u64; 5] {
        [
            self.n_col as u64,
            self.in_frac as u64,
            self.r_frac as u64,
            self.eps_magnitude,
            self.accuracy_bits as u64,
        ]
    }


    /// VERIFIER-VALIDATED BY EQUALITY: every field derived from something the
    /// verifier already holds, rather than accepted because it was absorbed.
    ///
    /// * `n_col` — the row width of the buffer, a public dimension.
    /// * `in_frac` — the frac of the buffer being normalized. This is the row
    ///   that closes T1: with `in_frac` pinned there is exactly one `ms_frac`,
    ///   the honest integer mean-square is the one clause (2) decodes, and a
    ///   prover has no `in_frac` left to SEARCH for a field-wraparound alias.
    /// * `eps_magnitude` — a public constant of the statement
    ///   ([`RMSNORM_EPS_MAGNITUDE`]); free and uncapped it feeds straight into
    ///   `wide::fixed_point_to_field` and moves `s` by an arbitrary amount.
    /// * `accuracy_bits` — the certificate's own strength. UNDER-declaring is the
    ///   attack (a smaller `accuracy_bits` widens the accepted residual band), so
    ///   this is an equality against the required strength, not a `<=`. The
    ///   callers with no derived value to state an equality against instead get
    ///   the FLOOR row, which [`Self::check_geometry_bound_to`] applies
    ///   unconditionally — see [`RSQRT_ACCURACY_BITS`].
    ///
    /// `r_frac` is deliberately NOT derived HERE: it is a precision choice, and
    /// once `in_frac` is pinned clause (4) forces
    /// `r_mag²·s_mag ≈ 2^(2·r_frac+s_frac)` for whatever `r_frac` is declared, so
    /// every accepted pair denotes the same real `r`.
    ///
    /// # That argument was TESTED, not inherited — and "bound by nothing else" was WRONG
    ///
    /// This paragraph used to end "It is bound by [`Self::absorb`] and by nothing
    /// else, and that is the honest statement of its status."
    /// `resident::model::train_sound::tests::the_rmsnorm_r_frac_argument_holds_and_here_is_why`
    /// executed it (`archive:verifier-boundary` finding #7) and measured three things:
    ///
    ///  * **The conclusion holds.** Clause (4)'s accepted set of REAL `r` is
    ///    contained in the `r_frac`-free analytic band `r²s ∈ (1±2^-acc)` at every
    ///    declared frac — measured at `r_frac ∈ {k−2, k, k+2, k+6}` and
    ///    `accuracy_bits ∈ {0, 8}`. `r_frac` chooses the GRID inside the band, not
    ///    the band. A prover that re-derives every row scale at `r_frac + δ`
    ///    (δ = 1, 2, 4, 8) VERIFIES, with the real row scale moving by ≤ 7.5e-4
    ///    relative — under the honest frac's own ulp.
    ///  * **It is bound by MORE than the absorb, at two of the three training
    ///    sites.** `resident::head::backward_sound::certified_rf` rebuilds the
    ///    row-scale operand as `r_magnitude·2^-r_frac`, and
    ///    `resident::model::sound::validate_exponent_rows` derives `attn.n1` and
    ///    `mlp.gate` from `scale::leaf_frac` of THAT vector. So a moved `r_frac`
    ///    is refused by an EQUALITY row, off-by-one, both directions
    ///    (`attn.n1 declared 8 recomputed 9 / 7`, `mlp.gate 18 vs 19 / 17`). At
    ///    the HEAD there is no such downstream exponent and the validator does
    ///    return `Ok`, but the step still rejects — the declaration is absorbed,
    ///    so the transcript diverges.
    ///  * **What the measurement DOES turn up is not `r_frac`'s.** At
    ///    `accuracy_bits = 0` the band's lower end is 0, so the accepted set's
    ///    lower end is the grid floor `2^-r_frac` and that DOES move with the
    ///    declaration (measured 2.5e-1 at frac 2 down to 9.8e-4 at frac 10). That
    ///    is the one-sided-band defect [`Self::check_geometry_bound_to`]'s doc
    ///    already records: at `acc = 0` a prover can take `m = 1` at the HONEST
    ///    frac and get `r = 2^-k` already. Fixing `accuracy_bits` closes it;
    ///    deriving `r_frac` would not.
    pub fn check_bound_to(&self, n_col: usize, in_frac: u32, accuracy_bits: u32) -> Result<(), RmsParamFault> {
        self.check_geometry_bound_to(n_col, in_frac)?;
        if self.accuracy_bits != accuracy_bits {
            return Err(RmsParamFault::Accuracy { declared: self.accuracy_bits, derived: accuracy_bits });
        }
        Ok(())
    }

    /// [`Self::check_bound_to`] without the `accuracy_bits` EQUALITY row, for the
    /// callers that hold no independent value to derive it from.
    ///
    /// # Honest scoping — the resident TRAINING path is one of these
    ///
    /// `accuracy_bits` is not a field of `TrainStepPublic` and reaches the
    /// verifier only inside these very params, so there is nothing to state an
    /// equality against; [`Self::absorb`] is all that was available there.
    ///
    /// # The one-sided band, CLOSED 2026-08-05
    ///
    /// This doc used to end by recording that the training fixture ran
    /// `accuracy_bits = 0`, at which clause (4)'s band is `|r²·s_mag − 2^rfb| <
    /// 2^rfb` — one-sided, admitting an arbitrarily SMALL `r` — and that it was
    /// NOT fixed. It is fixed now, in two places, and neither of them is "move an
    /// unbound value into the statement and call it bound":
    ///
    ///  * [`crate::rsqrt::MIN_RSQRT_ACCURACY_BITS`] is a fail-closed clause (4a)
    ///    inside `check_rsqrt_approx` itself, so all six verifiers that ride it
    ///    inherit the refusal whether or not they validate anything.
    ///  * this function carries the FLOOR row, so a statement declaring a
    ///    degenerate strength is refused with a named
    ///    [`RmsParamFault::Accuracy`] BEFORE any row is decoded, rather than
    ///    row-by-row inside the primitive. A floor needs no derived value, which
    ///    is exactly why it fits the callers this function exists for.
    ///
    /// Over-declaring is monotonically safer (a strictly narrower band), so the
    /// row is `>=` and the 12/14/16 sites need no exception.
    pub fn check_geometry_bound_to(&self, n_col: usize, in_frac: u32) -> Result<(), RmsParamFault> {
        if self.accuracy_bits < RSQRT_ACCURACY_BITS {
            return Err(RmsParamFault::Accuracy {
                declared: self.accuracy_bits,
                derived: RSQRT_ACCURACY_BITS,
            });
        }
        if self.n_col != n_col {
            return Err(RmsParamFault::NCol { declared: self.n_col, derived: n_col });
        }
        if self.in_frac != in_frac {
            return Err(RmsParamFault::InFrac { declared: self.in_frac, derived: in_frac });
        }
        if self.eps_magnitude != RMSNORM_EPS_MAGNITUDE {
            return Err(RmsParamFault::Eps { declared: self.eps_magnitude, derived: RMSNORM_EPS_MAGNITUDE });
        }
        Ok(())
    }

}


/// The public epsilon integer, at `ms_frac`. Every construction site in the repo
/// uses `1`; naming it makes [`RmsNormParams::check_bound_to`] an equality
/// against a constant instead of a parameter a prover chooses.
pub const RMSNORM_EPS_MAGNITUDE: u64 = 1;

/// The rsqrt certificate strength every RMSNorm statement must declare AT LEAST.
///
/// One value, re-exported from [`crate::rsqrt::MIN_RSQRT_ACCURACY_BITS`] where
/// the primitive enforces it, so a statement-level row and the primitive's
/// clause (4a) cannot drift apart. See that constant for the executed forgery
/// this floor refuses and for why it is a floor and not an equality.
pub const RSQRT_ACCURACY_BITS: u32 = crate::rsqrt::MIN_RSQRT_ACCURACY_BITS;

/// Domain separator for [`RmsNormParams::absorb`]. Follows the
/// `zkml/<name>/vN` convention `scale.rs` states.
pub const RMSNORM_PARAMS_TAG: &[u8] = b"zkml/rmsnorm-params/v1";

/// Absorb a whole LIST of RMSNorm statements (one per layer) under one tag, with
/// the list length framed first so that `[a]` and `[a, a]` cannot collide, and
/// so that a per-layer list cannot be re-segmented.
pub fn absorb_rms_params_list(transcript: &mut Transcript, params: &[RmsNormParams]) {
    transcript.absorb_bytes(RMSNORM_PARAMS_TAG);
    let mut words = Vec::with_capacity(1 + params.len() * 5);
    words.push(params.len() as u64);
    for p in params {
        words.extend_from_slice(&p.encode());
    }
    transcript.absorb_u64s(&words);
}

/// Which field of an [`RmsNormParams`] failed its equality derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RmsParamFault {
    NCol { declared: usize, derived: usize },
    InFrac { declared: u32, derived: u32 },
    Eps { declared: u64, derived: u64 },
    Accuracy { declared: u32, derived: u32 },
}

#[derive(Clone, Debug)]
pub struct RmsNormChainedProof<F: PrimeField> {
    pub sum_sq: F,
    pub sumsq: SumsqProof<F>,
    pub r_magnitude: u64,
    pub batch: BatchTwoProof<F>,
}

/// Verifier for `prove_rmsnorm_chained`.
pub fn verify_rmsnorm_chained<F: PrimeField>(
    p: &RmsNormParams,
    y_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &RmsNormChainedProof<F>,
) -> Option<EvalClaim<F>> {
    if y_claim.point.len() != p.n_col {
        return None;
    }
    p.absorb(transcript);
    let x_claim_a = verify_sumsq_virtual(proof.sum_sq, p.n_col, transcript, &proof.sumsq)?;

    let ms_frac = p.ms_frac();
    let eps_field: F = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let s_field = proof.sum_sq * wide::pow2::<F>(-(p.n_col as i32)) + eps_field;
    if !crate::rsqrt::check_rsqrt_approx(
        s_field, proof.r_magnitude, p.r_frac, ms_frac, p.accuracy_bits, p.s_mag_bits::<F>(),
    ) {
        return None;
    }
    let r_field: F = wide::fixed_point_to_field(false, proof.r_magnitude, p.r_frac);
    transcript.absorb_field_elements(&[proof.sum_sq, r_field]);

    let x_b_val = y_claim.value * r_field.inverse()?;
    verify_batch_two(p.n_col, &x_claim_a.point, x_claim_a.value, &y_claim.point, x_b_val, transcript, &proof.batch)
}

// ---------------------------------------------------------------------------
// RoPE, commit-nothing: y_claim → x_claim through a fixed public rotation.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RopeChainedProof<F: PrimeField> {
    pub matmul: MatmulPublicBProof<F>,
}

/// Verifier for `prove_rope_chained`.
pub fn verify_rope_chained<F: PrimeField>(
    rope: &Matrix<F>,
    y_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &RopeChainedProof<F>,
) -> Option<EvalClaim<F>> {
    verify_matmul_public_b(0, rope, y_claim, transcript, &proof.matmul)
}

// ---------------------------------------------------------------------------
// STARK bet, WS4: RMSNorm + RoPE on EXTENSION challenges. Witness in base
// Goldilocks; the claim point/value in GF(p²). The rsqrt residual check stays
// entirely in base (Σx² is a revealed base scalar, so `s` and `r` are base);
// only the reduced claims move to the extension.
// ---------------------------------------------------------------------------

pub use crate::goldilocks::lift as lift_n;

/// eq(z, ·) weights over the extension, z[0] = LSB (sum-check order).
pub use crate::goldilocks::eq_weights as eq_ext;

#[derive(Clone, Debug)]
pub struct SumsqProofExt {
    pub sumcheck: SumcheckExtProof,
    pub f_final: En,
}

/// Verifier for `prove_sumsq_virtual_ext`.
pub fn verify_sumsq_virtual_ext(
    claimed_sum: Bn,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &SumsqProofExt,
) -> Option<EvalClaim<En>> {
    let (point, expected) = sumcheck_ext::verify(claimed_sum, n_vars, &proof.sumcheck, transcript)?;
    if expected != proof.f_final * proof.f_final {
        return None;
    }
    Some(EvalClaim { point, value: proof.f_final })
}

#[derive(Clone, Debug)]
pub struct RmsNormChainedProofExt {
    pub sum_sq: Bn,
    pub sumsq: SumsqProofExt,
    pub r_magnitude: u64,
    pub batch: BatchTwoProofExt,
}

/// Verifier for `prove_rmsnorm_chained_ext`.
pub fn verify_rmsnorm_chained_ext(
    p: &RmsNormParams,
    y_claim: &EvalClaim<En>,
    transcript: &mut Transcript,
    proof: &RmsNormChainedProofExt,
) -> Option<EvalClaim<En>> {
    if y_claim.point.len() != p.n_col {
        return None;
    }
    p.absorb(transcript);
    let x_claim_a = verify_sumsq_virtual_ext(proof.sum_sq, p.n_col, transcript, &proof.sumsq)?;

    let ms_frac = p.ms_frac();
    let eps_field: Bn = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let s_field = proof.sum_sq * wide::pow2::<Bn>(-(p.n_col as i32)) + eps_field;
    if !crate::rsqrt::check_rsqrt_approx(
        s_field, proof.r_magnitude, p.r_frac, ms_frac, p.accuracy_bits, p.s_mag_bits::<Bn>(),
    ) {
        return None;
    }
    let r_field: Bn = wide::fixed_point_to_field(false, proof.r_magnitude, p.r_frac);
    transcript.absorb_field_elements(&[proof.sum_sq, r_field]);

    let x_b_val: En = y_claim.value * lift_n(r_field.inverse()?);
    verify_batch_two_ext(p.n_col, &x_claim_a.point, x_claim_a.value, &y_claim.point, x_b_val, transcript, &proof.batch)
}

// ---------------------------------------------------------------------------
// Multi-row (S-query) RMSNorm: `2^n_row_vars` rows, each row RMS-normed by its
// OWN rsqrt `r_r`. `y[r,c] = x[r,c]·r_r`. Reduces a y-matrix claim to an x-matrix
// claim via TWO sum-checks: (a) per-row sum-of-squares bound to x by an
// RLC-over-rows `Σ_r eq(τ,r)·Σ_c x[r,c]² = prove3(eq_row, x, x)` (so every
// revealed `sum_sq_r` — hence `r_r` — is correct); (b) `y=x·r` reduced against
// the PUBLIC weight `w[i]=eq_ρ[i]·r_{row(i)}` via `prove_ext(w, x)`. The two
// x-claims fuse by `batch_two`.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RmsNormMatrixProofExt {
    pub sum_sq: Vec<Bn>,          // per row
    pub r_magnitude: Vec<u64>,    // per row
    pub sumsq3: Sumcheck3ExtProof,
    pub x_final_a: En,
    pub y_sumcheck: SumcheckExtProof,
    pub x_final_b: En,
    pub batch: BatchTwoProofExt,
}

/// Verifier for `prove_rmsnorm_matrix_chained_ext`.
pub fn verify_rmsnorm_matrix_chained_ext(
    p: &RmsNormParams,
    n_row_vars: usize,
    y_claim: &EvalClaim<En>,
    transcript: &mut Transcript,
    proof: &RmsNormMatrixProofExt,
) -> Option<EvalClaim<En>> {
    // §5.6 ROW 5 — THE SCREEN GOES ABOVE THE SHIFT, NOT BELOW IT. The arity pin
    // below does bound `p.n_col`, and the in-body comment further down says so —
    // but it says it one line too late: `1usize << p.n_col` is evaluated FIRST
    // and panics in debug at `n_col >= 64`. Release masked the shift and then
    // failed closed, which is why this only ever showed up as a debug/release
    // divergence. `n_row_vars` is the caller's, not the wire's, but it is shifted
    // and added here too, so it is bounded by the same ceiling rather than by
    // trust in today's callers.
    if !p.is_admissible() || n_row_vars > zkml_verifier::model_statement::MAX_LOG2_DIM {
        return None;
    }
    let (rows, cols) = (1usize << n_row_vars, 1usize << p.n_col);
    if y_claim.point.len() != n_row_vars + p.n_col
        || proof.sum_sq.len() != rows
        || proof.r_magnitude.len() != rows
    {
        return None;
    }
    // ROUND 11 — THE TWO ROWS THAT NEED NO DERIVED VALUE, PAID HERE SO EVERY
    // CALLER INHERITS THEM.
    //
    // `RmsNormParams` reaches ~15 verify structs. The resident family validates
    // it up front through `RmsNormParams::check_geometry_bound_to`; that
    // function has exactly three call sites in the tree and all three are
    // resident. The host `_ext` family had no validation preamble at all, so
    // this verifier absorbed the struct and then spent `p.eps_magnitude` at face
    // value — and epsilon is a MULTIPLICATIVE knob on every row scale. Executed
    // at `zkml_proto::stark::norm::tests::the_rmsnorm_verifier_refuses_an_epsilon_that_is_not_the_public_constant`:
    // a whole forward built at eps = 16.0 (against a mean square of ~0.02)
    // moves every row scale ~15x, certifies honestly, and VERIFIED. Round 10's
    // class, and its closing paragraph again — the fix existed one directory
    // over.
    //
    // The guard goes in the PRIMITIVE, not in each of the ~15 callers, because
    // these two rows are the ones that need no independently-derived value: the
    // epsilon is an equality against a public constant, and the accuracy floor
    // is a floor. `n_col` is pinned by the `y_claim` arity above AND, since
    // §5.6 row 5, by `is_admissible` above THAT — the arity pin is a check and
    // not a screen, and the shift it was supposed to protect ran before it.
    //
    // `in_frac` is deliberately NOT here. It DOES need a derived value — the
    // realized frac of the producing buffer's own cast reveal — which this
    // primitive does not hold and the host family never computes. That residual
    // is written up in REDTEAM_ROUND11.md; it is the one row of
    // `check_geometry_bound_to` that cannot be paid locally.
    if p.eps_magnitude != RMSNORM_EPS_MAGNITUDE || p.accuracy_bits < RSQRT_ACCURACY_BITS {
        return None;
    }
    p.absorb(transcript);
    let ms_frac = p.ms_frac();
    let eps_field: Bn = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    // Per-row rsqrt correctness (public check on the revealed sum_sq_r, r_r).
    let mut r_field = Vec::with_capacity(rows);
    for r in 0..rows {
        let s_field = proof.sum_sq[r] * wide::pow2::<Bn>(-(p.n_col as i32)) + eps_field;
        if !crate::rsqrt::check_rsqrt_approx(
            s_field, proof.r_magnitude[r], p.r_frac, ms_frac, p.accuracy_bits, p.s_mag_bits::<Bn>(),
        ) {
            return None;
        }
        r_field.push(wide::fixed_point_to_field::<Bn>(false, proof.r_magnitude[r], p.r_frac));
    }
    transcript.absorb_field_elements(&proof.sum_sq);
    transcript.absorb_field_elements(&r_field);

    // (a) verify the sumsq RLC: claimed_sum = Σ_r eq(τ,r)·sum_sq_r.
    let tau: Vec<En> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau = eq_ext(&tau);
    let claimed_a: En = (0..rows).map(|r| eq_tau[r] * lift_n(proof.sum_sq[r])).sum();
    let n_vars = n_row_vars + p.n_col;
    let (kpt_a, expected_a) = sumcheck_ext::verify3_ext(claimed_a, n_vars, &proof.sumsq3, transcript)?;
    let a_vec: Vec<En> = (0..rows * cols).map(|i| eq_tau[i / cols]).collect();
    let a_final = eval_ext_mle(&a_vec, &kpt_a);
    if expected_a != a_final * proof.x_final_a * proof.x_final_a {
        return None;
    }
    let x_claim_a = EvalClaim { point: kpt_a, value: proof.x_final_a };

    // (b) verify y = x·r against the public weight w.
    let eq_rho = eq_ext(&y_claim.point);
    let w: Vec<En> = (0..rows * cols).map(|i| eq_rho[i] * lift_n(r_field[i / cols])).collect();
    let (kpt_b, expected_b) = sumcheck_ext::verify_ext(y_claim.value, n_vars, &proof.y_sumcheck, transcript)?;
    let w_final = eval_ext_mle(&w, &kpt_b);
    if expected_b != w_final * proof.x_final_b {
        return None;
    }
    let x_claim_b = EvalClaim { point: kpt_b, value: proof.x_final_b };

    verify_batch_two_ext(n_vars, &x_claim_a.point, x_claim_a.value, &x_claim_b.point, x_claim_b.value, transcript, &proof.batch)
}

#[derive(Clone, Debug)]
pub struct RopeChainedProofExt {
    pub matmul: MatmulPublicBProofExt,
}

/// Verifier for `prove_rope_chained_ext`.
pub fn verify_rope_chained_ext(
    rope: &Matrix<Bn>,
    y_claim: &EvalClaim<En>,
    transcript: &mut Transcript,
    proof: &RopeChainedProofExt,
) -> Option<EvalClaim<En>> {
    verify_matmul_public_b_ext(0, rope, y_claim, transcript, &proof.matmul)
}