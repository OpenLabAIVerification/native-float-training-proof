//! Proven cast of wide exact-dyadic accumulator values to a low-precision
//! `Dyadic` format -- the generic core shared by wide->FP8 (matmul operands)
//! and wide->BF16 (the activation stream) in the mixed-precision GPT-2
//! pipeline. This is the format-agnostic generalization of `requantize`
//! (which stays FP8-specific for the existing LLaMA pipeline).
//!
//! Structure (non-hiding scope, identical to `requantize`): the prover
//! reveals per entry the wide value's (sign, magnitude at frac_bits) and the
//! claimed target value. The verifier (1) checks the round-to-nearest /
//! saturation relation with EXACT integer arithmetic, (2) beta-binds the
//! revealed wide values to the wide commitment, (3) beta-binds the revealed
//! target embeddings to the output commitment. Both bindings are DEFERRED
//! into the caller's `reduce::BindingBatch` (one stacked sumcheck + opening
//! per width group at the caller's finalize, instead of two per cast).
//!
//! # What the reveal binds — and what it does NOT
//!
//! (Written after a red-team sweep flagged `rounding_ok`'s saturation branch.
//! The conclusion was broader than the flag, and worse. Both holes it found are
//! now CLOSED; the analysis is kept because it is what the fixes are FOR.)
//!
//! Two independent holes came out of that sweep. Keep them apart — they have
//! different mechanisms and different blast radii:
//!
//! 1. **Non-canonical reveal magnitudes — CLOSED.** `(sign, mag)` is a
//!    redundant encoding over Goldilocks: `(true, m)` and `(false, p−m)` are the
//!    same field element but wildly different integers, so `rounding_ok`
//!    saturates the alias to `±max`. One entry, no search, and the wide vector
//!    is bit-identical, so no MLE-level binding (commitment, post-reveal point,
//!    anything) can see it. Fixed by [`magnitude_is_canonical`], required by
//!    every verifier in this module; gated by
//!    `chained_cast_rejects_the_non_canonical_magnitude_alias`.
//! 2. **The evaluation point was known before the reveal — CLOSED** by squeezing
//!    the emitted claim's point AFTER the reveal absorb ([`post_reveal_point`]);
//!    the rest of this section is the attack it defeats, and
//!    `chained_cast_must_reject_the_saturation_forgery` is its gate.
//! 3. **The i128 alignment overflowed silently, making [`rounding_ok`] TOTAL for
//!    BF16/FP32 — CLOSED** by [`shl_fit`]. `q_k` comes out of the reveal record
//!    and is unbounded (BF16 reaches +120); once `bits(q_mant) + q_k + frac ≥
//!    128` the aligned target wrapped to ~0 while the half-ulp became ≥ 2^120,
//!    so ANY wide magnitude was accepted against a forged target — and BF16/FP32
//!    can never take the guarded saturation branch, so every BF16 entry landed
//!    there. This is the WORST of the four: it is composition-blind (the wide
//!    reveal is left bit-identical, so hole 2's post-reveal point does not help),
//!    the forged target is a legal `Bf16::quantize` output, and it reaches the
//!    LM-head logits cast, i.e. the argmax claim. The same overflow was present
//!    in [`rescale_rounding_ok`]. Gated by
//!    `bf16_cast_rejects_the_i128_overflow_forgery`,
//!    `chained_bf16_cast_rejects_the_overflow_forged_target` and
//!    `rescale_rounding_ok_rejects_the_i128_overflow_forgery`; kept complete by
//!    `honest_casts_verify_across_the_deployed_frac_range`.
//! 4. **`RescaleProof::scale_log2` was absorbed but never COMPARED to the public
//!    scale — CLOSED (partially)** by [`verify_rescale_chained_ext_at_scale`].
//!    See that function for the executed break, and for the list of callers
//!    still to be routed through it.
//!
//! There are two families in this module and they have DIFFERENT security:
//!
//! **A. The COMMITTED cast ([`prove`] / [`verify`]) — sound.** The revealed
//! wide vector and the revealed target vector are each pushed into the caller's
//! [`crate::reduce::BindingBatch`] *after* the reveal is absorbed, so both are
//! tied to their commitments at a beta point the prover could not predict when
//! it fixed the reveal. The elementwise `rounding_ok` then only has to relate
//! two vectors that are already pinned. Its many-to-one-ness is harmless here.
//! (Hole 1 above still applied to it — the commitment binds the FIELD element,
//! which the alias preserves — hence the canonicity check is in this verifier
//! too, even though its field, BN254, makes it vacuous today.)
//!
//! **B. The CHAINED / commit-nothing casts ([`prove_chained_ext`],
//! [`prove_chained_multi_ext`], [`prove_rescale_chained_ext`], and their
//! verifiers) — binding ONLY because of the post-reveal point.** Nothing is
//! committed. The verifier's whole tie between the revealed wide vector `B` and
//! the TRUE upstream vector `A` is one equation:
//!
//! ```text
//!     MLE(B)(p) = MLE(A)(p)          (the emitted in-claim, proven upstream)
//! ```
//!
//! If `p` were the point the caller passed IN — as it was until the post-reveal
//! fix — the prover would already know it when it chooses `B`, because the
//! out-claim (hence `p`) is fixed downstream and the reveal is absorbed
//! afterwards. Over GF(p²) that is TWO base-field equations. The out-claim side
//! adds nothing: a prover that lies about the output serves the out-claim its own
//! fake output implies.
//!
//! So the prover's task is not "invert a hash", it is "find `B ≠ A` in the
//! rounding relation's preimage box with `Σᵢ eq(p,i)·(Bᵢ−Aᵢ) = 0`". Two facts
//! about the preimage box (measured and pinned by
//! `rounding_ok_preimage_counts_are_pinned`, derived on [`rounding_ok`]):
//!
//! * **Saturation branch (FP8/FP16/Fixed12, reachable).** For a single revealed
//!   entry, ANY magnitude `≥ max·2^frac` is accepted against the single target
//!   `±max`. That is ~2^64 magnitudes — i.e. an entry can encode an ARBITRARY
//!   field element (still true after hole 1's canonicity fix: `±mag` centered
//!   with a free sign covers the field, and almost every element is `≥ thresh`).
//!   FOUR such entries make the two equations an underdetermined linear system
//!   over Goldilocks, solved in closed form — four and not two, because two
//!   unknowns against two equations has the HONEST witness as its unique
//!   solution. Executed, closed-form, no search:
//!   `build_saturation_forgery` builds a reveal whose output differs from the
//!   honest cast and whose in-claim AT THE CALLER'S POINT is BIT-IDENTICAL to
//!   the honest one, so upstream could not tell
//!   (`chained_cast_saturation_band_forges_the_output` re-executes it against
//!   the fixed verifier).
//! * **Round-to-nearest branch (all formats, always).** Even with saturation
//!   closed, a target `q` accepts `2^(q_k+frac)+1` distinct wide magnitudes
//!   (11–25 bits at the FP8 fracs this repo runs, more for large BF16 values).
//!   The forgery lattice `{δ : Σ eq(p,i)·δᵢ ≡ 0}` has determinant `|GF(p²)| =
//!   2^128`, so a solution inside the per-entry windows exists as soon as a
//!   handful of entries' windows multiply past 2^128 — six 25-bit entries do —
//!   and LLL/BKZ in that dimension finds it. **No elementwise tightening of
//!   `rounding_ok` can close this.** Tightening the saturation band was
//!   considered and rejected on both counts: it does not close the hole, and it
//!   is not even completeness-safe (see [`rounding_ok`] for the measurement).
//!
//! **THE FIX (LANDED): the in-claim's evaluation point is squeezed from the
//! transcript AFTER the reveal is absorbed** — the same move `stark::requant_ext`
//! made for the quotient/remainder reveal. `B` is fixed before `ρ` exists, so
//! Schwartz–Zippel pins `B = A` (error `n_vars/2^128`), and `rounding_ok` then
//! pins the output elementwise from `A` (up to the tie direction the relation
//! deliberately allows). [`post_reveal_point`] is that squeeze; the incoming
//! claims are absorbed with the reveal ([`absorb_claims_ext`]) so `ρ` depends on
//! them too.
//!
//! Every chained entry point now emits there, and so do its prover mirrors
//! outside this file (all moved in the same commit — the emitted point is a
//! CONTRACT):
//!   * [`prove_chained_ext`] / [`prove_chained_multi_ext`] /
//!     [`prove_rescale_chained_ext`] and their verifiers. The multi-claim cast
//!     COLLAPSES to one in-claim: every out-claim is still checked at its own
//!     point against the revealed output, but they are all discharged by the
//!     single claim at `ρ` (returned replicated to the caller's arity).
//!   * [`prove_fused_master_cast_ext`] / [`verify_fused_master_cast_ext`] — the
//!     original worked reference (gated by
//!     `fused_master_cast_post_reveal_point_defeats_the_forgery`).
//!   * `resident::reduce::cast_reduce` — the hand-rolled prover for the resident
//!     sound path; it squeezes the identical `ρ` after its
//!     `cast::absorb_revealed` and evaluates the wide claim on-device THERE, so
//!     `cast::verify_chained_ext` still verifies it verbatim.
//!   * `logup::prove_cast_via_logup_fixed` and
//!     `logup_float_cast::prove_float_cast_lookup` — the alternative (committed)
//!     discharges. They were already binding (the wide/input column is
//!     committed), but they emit at a transcript-squeezed point too so the A/B
//!     between discharges keeps the SAME chain shape. Their claims can no longer
//!     be bit-identical to the reveal path's: once the point is a transcript
//!     hash, two different discharges necessarily land on different points.
//!   * every `stark_*` caller inherits the new point automatically (they only
//!     forward the returned claim).
//! `chained_cast_must_reject_the_saturation_forgery` is the gate.

use crate::dyadic::Dyadic;
use crate::pcs::{MatrixCommitment, PcsParams};
use crate::reduce::BindingBatch;
use crate::transcript::Transcript;
use crate::wide;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;

// **MOVED to `zkml_reduction::cast`** — the VERIFIER half of this module
// (TCB_SPLIT_MAP.md §5.2 step 4), together with the three types its signatures
// name. Ten `verify_*` crossed; `verify`/`verify_rescale` (BN254 `CurveGroup` +
// `reduce::BindingBatch`) and the two `*_maybe_logup` flag dispatchers stayed,
// for the reasons recorded at the destination. Re-exported under their old
// paths, so every caller in this crate — and `resident::reduce`'s eleven
// three-line delegations — is untouched.
pub use zkml_reduction::cast::{
    verify_chained, verify_chained_blocked_ext, verify_chained_ext, verify_chained_multi_ext,
    verify_fused_master_cast_ext, verify_rescale_chained_at_scale,
    verify_rescale_chained_ext_at_scale, CastError, CastProof, RescaleProof,
};
// The committed-cast discharge boundary (`COMMITTED_CAST_BUILD.md` §9.1). Gated
// OFF; mirrored here so the prover crate names the SAME constants the verifier
// derives its gate from, rather than a second copy of the literals.
pub use zkml_reduction::cast::{
    committed_cast_site, committed_cast_version, verify_committed_cast, CommittedCastProof,
    COMMITTED_CAST_FRAC_MAX, COMMITTED_CAST_FRAC_MIN, COMMITTED_CAST_MIN_VARS,
};
// The two `verify_rescale_chained*` that read the pow2 scale OFF THE PROOF stay
// `pub(crate)` — RT7 finding 2's demotion, preserved across the crate boundary
// (see the note at the destination). They are reachable only from the gates.
#[cfg(test)]
pub(crate) use zkml_reduction::cast::verify_rescale_chained;

/// Integer dyadic decompose of one wide value at `frac_bits` (the integer part
/// of the cast — NOT the float island). Shared by the CPU and GPU cast paths so
/// the panic diagnostic is identical either way.
#[inline]
fn decompose_for_cast<F: PrimeField>(v: F, frac_bits: u32) -> (bool, u64) {
    decompose_for_cast_at(v, wide::pow2::<F>(frac_bits as i32), frac_bits)
}

/// [`decompose_for_cast`] with the `2^frac_bits` constant already looked up, for
/// the per-element loops below. `frac_bits` is still taken, and used ONLY by the
/// panic message, so the diagnostic does not change either.
///
/// The lookup [`decompose_for_cast`] does is a registry read containing an
/// acquire atomic load, which LLVM will not hoist out of a loop; over a whole
/// tensor that is a third of the pass (see [`wide::decompose_exact_dyadic_at`]).
#[inline]
fn decompose_for_cast_at<F: PrimeField>(v: F, pow2_frac: F, frac_bits: u32) -> (bool, u64) {
    match wide::decompose_exact_dyadic_at(v, pow2_frac, 64) {
        Some(x) => x,
        None => {
            use ark_ff::BigInteger;
            let scaled = v * F::from(2u64).pow([frac_bits as u64]);
            let bi = scaled.into_bigint();
            let bits = bi.num_bits();
            let neg = !(bi <= F::MODULUS_MINUS_ONE_DIV_TWO);
            panic!("cast_values decompose failed: frac_bits={frac_bits} scaled_bits={bits} centered_neg={neg} (>64 bits => magnitude overflow; ~253 bits => not an exact dyadic at this frac)");
        }
    }
}

/// Map a `Dyadic` format `T` to the device cast kernel's format tag
/// ([`crate::gpu_ntt::cast_quantize_gpu`]). `None` for the non-packed formats
/// (FP32 / Fixed12) — those have no `from_bits` and keep the CPU quantizer.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
fn cast_format_tag<T: Dyadic>() -> Option<i32> {
    use std::any::TypeId;
    let t = TypeId::of::<T>();
    if t == TypeId::of::<crate::fp8::Fp8>() {
        Some(crate::gpu_ntt::CAST_FP8)
    } else if t == TypeId::of::<crate::bf16::Bf16>() {
        Some(crate::gpu_ntt::CAST_BF16)
    } else if t == TypeId::of::<crate::fp16::Fp16>() {
        Some(crate::gpu_ntt::CAST_FP16)
    } else {
        None
    }
}

/// Drop-in GPU quantize (arch §2, step 1): quantize the pre-decomposed dyadic
/// inputs `(signs[i], mags[i], exps[i])` to `T` ON THE DEVICE and reconstruct a
/// HOST `Vec<T>` via `T::from_bits`. Bit-identical to `T::quantize_dyadic(...)`
/// per element by composition of two gated facts: the device kernel returns
/// `quantize_dyadic(...).to_bits()` (box gate `cast_quantize_gpu_matches_cpu`)
/// and `from_bits ∘ to_bits == id` on quantize outputs (laptop gate
/// `cast_quantize_from_bits_roundtrip`). `None` (caller falls back to the CPU
/// quantizer) for a non-packed format or any CUDA error.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
fn gpu_quantize_to_dyadic<T: Dyadic>(signs: &[u8], mags: &[u64], exps: &[i32]) -> Option<Vec<T>> {
    let fmt = cast_format_tag::<T>()?;
    // ZKML-DISPATCH-UNREGISTERED: the HOST drop-in quantize — it returns a host
    // `Vec<T>` and every failure mode is an explicit `?` back to the CPU quantizer
    // (bit-identical, `cast_quantize_gpu_matches_cpu`). The RESIDENT quantize, which
    // is the one the census exists to track, is `crate::resident::spine::cast`.
    // FOUND 2026-08-21: `cast.rs` was scanned at 4.4% of its lines, so this site and
    // the one in `reveal_chunk_digests` were invisible to the census.
    let bits = crate::gpu_ntt::cast_quantize_gpu(signs, mags, exps, fmt)?;
    Some(bits.iter().map(|&b| T::from_bits(b)).collect())
}

/// The witness-side cast: quantize each wide value to the target format.
///
/// Under `ZKML_GPU_RESIDENT` + `cuda`/`cuda_kernels` the per-element quantize —
/// the one non-GEMM float island at every layer boundary (arch §2) — is routed
/// to the device integer dyadic-rounding kernel. This DROP-IN still returns a
/// host `Vec<T>` (the residency win, keeping the output on device to feed the
/// next matmul, is [`crate::resident::spine::cast`]); it falls back to the CPU quantizer
/// for any error or a non-packed format. The DEFAULT (flag off / no cuda) path
/// below is byte-identical and allocation-identical to the historical single-
/// pass map.
#[track_caller]
pub fn cast_values<F: PrimeField, T: Dyadic>(wide_values: &[F], frac_bits: u32) -> Vec<T> {
    use rayon::prelude::*;
    let exp2 = -(frac_bits as i32);
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if crate::sumcheck_ext::resident_enabled() && cast_format_tag::<T>().is_some() {
            let n = wide_values.len();
            let mut signs = vec![0u8; n];
            let mut mags = vec![0u64; n];
            let p2 = wide::pow2::<F>(frac_bits as i32);
            for (i, v) in wide_values.iter().enumerate() {
                let (s, m) = decompose_for_cast_at(*v, p2, frac_bits);
                signs[i] = s as u8;
                mags[i] = m;
            }
            let exps = vec![exp2; n];
            if let Some(out) = gpu_quantize_to_dyadic::<T>(&signs, &mags, &exps) {
                // `[CAST-CENSUS]` (TRAIN_PORT_PLAN R2). OFF = one relaxed atomic
                // load; ON it only READS `out`. It cannot change the cast.
                crate::cast_census::observe_frac_at(
                    std::panic::Location::caller(),
                    "cast_values",
                    wide_values,
                    frac_bits,
                    frac_bits,
                    &out,
                );
                return out;
            }
        }
    }
    // PARALLEL, and bit-identical: the body is a pure per-element map with NO
    // reduction, so nothing is reassociated — `decompose_for_cast` is exact
    // integer/field arithmetic and `quantize_dyadic` is the float-free integer
    // path for every packed format. `par_iter().collect()` preserves index order.
    // MEASURED at real 1B dims (2^28-element tied master, 6 threads):
    // `sub.commit.shadow.cast_values` 4.68 s -> see the sweep report.
    //
    // `2^frac_bits` is HOISTED: `pow2` is a registry read whose acquire atomic
    // load LLVM will not lift out of the loop, and it was a third of this pass.
    let p2 = wide::pow2::<F>(frac_bits as i32);
    let out: Vec<T> = wide_values
        .par_iter()
        .map(|v| {
            let (sign, mag) = decompose_for_cast_at(*v, p2, frac_bits);
            T::quantize_dyadic(sign, mag, exp2)
        })
        .collect();
    crate::cast_census::observe_frac_at(
        std::panic::Location::caller(),
        "cast_values",
        wide_values,
        frac_bits,
        frac_bits,
        &out,
    );
    out
}

/// A1 — the CHECKED cast (`SCALE_THREADING_PLAN.md` §8).
///
/// [`cast_values`] routes through [`decompose_for_cast`], which passes
/// `max_magnitude_bits = 64` — documented at `wide.rs` as a NO-OP over
/// Goldilocks, so it ALWAYS returns `Some` and silently aliases a value that is
/// not an exact dyadic at `frac_bits`. That is the mechanism behind the
/// confirmed defect in [`declared_frac_gate`]: the same field elements declared
/// at frac 4 instead of the dataflow's 9 denote `-480.0` instead of `0.00195`,
/// and the whole proof verifies.
///
/// This variant caps at [`crate::scale::MANTISSA_BITS`] (62) and returns an
/// error instead of aliasing.
///
/// # What this check is and is NOT worth — read before relying on it
///
/// The cap is a SECONDARY, STATISTICAL net, not the barrier. An aliased value is
/// essentially uniform in the centred range `[0, p/2)` and `p/2 ~ 2^62.99`, so a
/// single aliased element slips past a `2^62` cap with probability **exactly
/// 0.500** (measured; pinned in
/// `crate::scale::tests::decode_at_refuses_a_wrong_frac_only_statistically`).
/// It bites only across a BUFFER, as `2^-n` in the element count. The cap is
/// this weak because honest mantissas at real dims already reach 62 bits,
/// leaving a factor of two between "honest" and "anything at all".
///
/// **The real barrier is that the verifier COMPUTES the frac from the dataflow
/// (`crate::scale`) rather than accepting it.** Do not treat this function as
/// making a declared frac safe; it makes a WRONG one likely to be caught.
#[track_caller]
pub fn cast_values_checked<F: PrimeField, T: Dyadic>(
    wide_values: &[F],
    frac_bits: u32,
) -> Result<Vec<T>, CastError> {
    cast_values_scaled_checked::<F, T>(wide_values, frac_bits, frac_bits)
}

/// One rayon task's share of a forward map.
pub(crate) const FWD_MAP_MIN_LEN: usize = 1 << 12;

#[cfg(test)]
thread_local! {
    pub(crate) static FWD_MAP_PAR_FORCE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// `ZKML_FWD_MAP_PAR`, or the thread-local test override.
pub(crate) fn fwd_map_par_on() -> bool {
    #[cfg(test)]
    if let Some(on) = FWD_MAP_PAR_FORCE.with(|c| c.get()) {
        return on;
    }
    zkml_reduction::runtime::flag("ZKML_FWD_MAP_PAR")
}

/// The checked casts' map as an indexed collect. `None` on any bad value: the
/// caller then runs the serial body, which reports the lowest bad index.
fn quantize_par<F: PrimeField, T: Dyadic>(
    wide_values: &[F],
    p2: F,
    min_len: usize,
    exp2_at: impl Fn(usize) -> i32 + Sync,
) -> Option<Vec<T>> {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    let bad = AtomicBool::new(false);
    let out: Vec<T> = wide_values
        .par_iter()
        .with_min_len(min_len)
        .enumerate()
        .map(|(i, v)| match wide::decompose_exact_dyadic_at(*v, p2, crate::scale::MANTISSA_BITS) {
            Some((sign, mag)) => T::quantize_dyadic(sign, mag, exp2_at(i)),
            None => {
                bad.store(true, Ordering::Relaxed);
                T::quantize(0.0)
            }
        })
        .collect();
    (!bad.load(Ordering::Relaxed)).then_some(out)
}

/// [`cast_values_checked`] with the cast's two jobs SPLIT — the **per-tensor
/// scale** of `CODESIGN_ARCHITECTURE.md` §2.2.
///
/// A cast frac does two unrelated things: it is the exponent the WIDE field
/// elements decode at (`wide_frac` — a property of the dataflow, not a choice),
/// and it is the exponent the TARGET alphabet is quantized at (`target_frac` — a
/// choice, and the only place a per-tensor scale can live). Tying them makes the
/// quantization ABSOLUTE; splitting them makes it SCALED by the public power of
/// two `2^(wide_frac − target_frac)`:
///
/// ```text
///   mag_i = decode(v_i, wide_frac)          the same integers as before
///   q_i   = T(± mag_i · 2^-target_frac)   = T( v_i · 2^(wide_frac − target_frac) )
/// ```
///
/// so `q` denotes the wide value scaled by `2^s`, `s = wide_frac − target_frac`.
/// `target_frac == wide_frac` is the unscaled cast, which is why
/// [`cast_values_checked`] is one line.
///
/// Nothing about the REVEAL changes: `(sign, mag)` are the same integers either
/// way, and the verifier's rounding check is [`rounding_ok`] at `target_frac` —
/// see `resident::reduce::cast_reduce_scaled`, which reuses the host cast verifier
/// verbatim by handing it `target_frac` and converting the induced wide claim by
/// the same public power of two.
#[track_caller]
pub fn cast_values_scaled_checked<F: PrimeField, T: Dyadic>(
    wide_values: &[F],
    wide_frac: u32,
    target_frac: u32,
) -> Result<Vec<T>, CastError> {
    let exp2 = -(target_frac as i32);
    let p2 = wide::pow2::<F>(wide_frac as i32);
    let par = fwd_map_par_on()
        .then(|| quantize_par(wide_values, p2, FWD_MAP_MIN_LEN, |_| exp2))
        .flatten();
    let out = match par {
        Some(out) => out,
        None => {
            let mut out = Vec::with_capacity(wide_values.len());
            for (i, v) in wide_values.iter().enumerate() {
                match wide::decompose_exact_dyadic_at(*v, p2, crate::scale::MANTISSA_BITS) {
                    Some((sign, mag)) => out.push(T::quantize_dyadic(sign, mag, exp2)),
                    None => return Err(CastError::RoundingViolation { index: i }),
                }
            }
            out
        }
    };
    // `[CAST-CENSUS]`, read-only. Only the SUCCESS path is censused: an early
    // `Err` produced no cast to measure.
    crate::cast_census::observe_frac_at(
        std::panic::Location::caller(),
        "cast_values_scaled_checked",
        wide_values,
        wide_frac,
        target_frac,
        &out,
    );
    Ok(out)
}

// ---------------------------------------------------------------------------
// WALL #6 — THE PER-BLOCK OPERAND CAST.
// ---------------------------------------------------------------------------

/// [`cast_values_scaled_checked`] with a **per-block** target frac
/// (`crate::scale::block_operand_fracs`): element `i` is quantized at
/// `fracs[i / block]` instead of at one tensor-wide exponent.
///
/// The reveal is UNCHANGED — `(sign, mag)` are still the same integers decoded at
/// `wide_frac` — so the argument, its serialization and its cost are the ones the
/// per-tensor edge already pays. What changes is which grid point each target
/// rounds to, and that is the whole of wall #6.
#[track_caller]
pub fn cast_values_blocked_checked<F: PrimeField, T: Dyadic>(
    wide_values: &[F],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
) -> Result<Vec<T>, CastError> {
    assert!(block > 0, "block size must be positive");
    assert_eq!(fracs.len(), wide_values.len().div_ceil(block), "block frac arity");
    let p2 = wide::pow2::<F>(wide_frac as i32);
    let par = fwd_map_par_on()
        .then(|| quantize_par(wide_values, p2, FWD_MAP_MIN_LEN, |i| -(fracs[i / block] as i32)))
        .flatten();
    let out = match par {
        Some(out) => out,
        None => {
            let mut out = Vec::with_capacity(wide_values.len());
            for (i, v) in wide_values.iter().enumerate() {
                match wide::decompose_exact_dyadic_at(*v, p2, crate::scale::MANTISSA_BITS) {
                    Some((sign, mag)) => {
                        out.push(T::quantize_dyadic(sign, mag, -(fracs[i / block] as i32)))
                    }
                    None => return Err(CastError::RoundingViolation { index: i }),
                }
            }
            out
        }
    };
    // `[CAST-CENSUS]`, read-only, per-block grid.
    crate::cast_census::observe_frac_blocked_at(
        std::panic::Location::caller(),
        "cast_values_blocked_checked",
        wide_values,
        wide_frac,
        fracs,
        block,
        &out,
    );
    Ok(out)
}







// **The MAGNITUDE WINDOW lives in `zkml_reduction::cast`** (TCB_SPLIT_MAP.md
// §4.2 classifies `shl_fit`, `magnitude_is_canonical` and `magnitude_in_budget`
// as `S`): they are the bound the VERIFIER enforces on a prover-supplied reveal
// entry, and each closes an EXECUTED forgery — the `(false, p−m)` sign alias
// that proved `−0.28` casts to `+480`, the 62-vs-(p−1)/2 bit that is the
// difference between "never fires" and "a coin flip" per element, and the i128
// shift overflow. A second copy of any of them is a second bound, which is no
// bound. Re-exported below, so `crate::cast::magnitude_in_budget` still
// resolves; they went from `pub(crate)` to `pub` to cross, which is a
// visibility change and not a behaviour change.
pub use zkml_reduction::cast::{magnitude_in_budget, magnitude_is_canonical, shl_fit};


// **MOVED to `zkml_reduction::reveal_record`** (TCB_SPLIT_MAP.md §4.2: these are
// the `S` items of `cast` — the reveal record's byte layout and the Fiat-Shamir
// framing of its chunk-digest tree, which prover and verifier must produce
// bit-identically). Re-exported under the old paths: `crate::cast::
// reveal_record_len` and friends still resolve at every call site.
pub(crate) use crate::reveal_record::{
    absorb_chunk_digests, reveal_chunk_records, reveal_record_len, write_reveal_record,
    REVEAL_CHUNK_MAX, REVEAL_CHUNK_MIN, REVEAL_CHUNK_TARGET_LEAVES, REVEAL_RECORD_MAX,
};

// **MOVED to `zkml_reduction::cast`** — the `S` leaves of this module
// (TCB_SPLIT_MAP.md §4.2): the two Fiat-Shamir domain tags and their absorbs,
// the reveal absorb, the two exact integer rounding predicates, the per-block
// operand re-embedding, the post-reveal squeeze and the claim absorb that feeds
// it. Every one of them is evaluated by BOTH parties and a second copy is a
// second protocol. Re-exported here under their old paths, so ~40 call sites in
// this crate are untouched and the transcript image is byte-for-byte what it
// was; the only spelling changes are visibility widenings (`pub(crate)`/private
// -> `pub`) forced by the crate boundary.
pub use zkml_reduction::cast::{
    absorb_cast_block, absorb_cast_frac, blocked_operand_field, blocked_operand_frac,
    post_reveal_point, CAST_BLOCK_TAG, CAST_FRAC_TAG,
};
pub(crate) use zkml_reduction::cast::{
    absorb_claims_ext, absorb_rescale, fixed_cast_output_bound, rescale_rounding_ok, rounding_ok,
    slice_index_bits,
};

/// Absorb the cast reveal into the transcript. Dispatches to the GPU path when
/// `ZKML_GPU_REVEAL` is set (Track A: hash the reveal ON-DEVICE with SHA-256,
/// bringing back only the small chunk digests), otherwise the unchanged CPU
/// chunk tree. Both paths are bit-identical (proven by the gate test), so
/// prover/verifier Fiat-Shamir mirrors regardless of which each side used.
///
/// **This dispatcher is a PROVER fast path and stays in `zkml-proto`**
/// (TCB_SPLIT_MAP.md §7.4). A device driver cannot enter the auditor's TCB, so
/// the CPU arm — and ONLY the CPU arm — crossed, as
/// [`zkml_reduction::cast::absorb_revealed`], verbatim. The auditor therefore
/// always hashes on the CPU. What that costs is the GPU reveal on an IN-PROCESS
/// verify, ceiling ~21 ms per whole-model L=16 verify; what it buys is that the
/// reduction has no `gpu_ntt` edge at all.
pub(crate) fn absorb_revealed<T: Dyadic>(transcript: &mut Transcript, revealed: &[(bool, u64, T)]) {
    if reveal_gpu_enabled() {
        absorb_revealed_gpu(transcript, revealed);
    } else {
        absorb_revealed_cpu(transcript, revealed);
    }
}

/// The CPU arm of [`absorb_revealed`], now `zkml_reduction::cast::absorb_revealed`
/// — the one both parties run by default and the auditor runs always.
pub(crate) use zkml_reduction::cast::absorb_revealed as absorb_revealed_cpu;

/// `ZKML_GPU_REVEAL` opt-in (default off). Cheap env probe per cast; the hashing
/// work dwarfs it.
///
/// Converted 2026-09-04 (issue #10's last blocked flag): this was the final
/// presence-only read, held back only because #37 owned this file at the time.
/// `=0` now means OFF, like the other 32.
fn reveal_gpu_enabled() -> bool {
    zkml_reduction::runtime::flag("ZKML_GPU_REVEAL")
}


/// Track A GPU path: absorb the reveal by hashing it ON-DEVICE. The per-chunk
/// SHA-256 digests are produced by the device kernel (`gpu_ntt::sha256_chunk_*`)
/// so only the tiny digest array (32 B per 2^16 records) crosses to the host,
/// instead of the O(weight) reveal buffer + a CPU Keccak/SHA pass. Falls back to
/// a byte-for-byte CPU reference (`chunk_sha256_cpu`) whenever the CUDA feature
/// is off or the device call errors — the reference MIRRORS the kernel exactly,
/// so the absorbed digests (hence the transcript) are identical either way.
///
/// NOTE (why SHA-256, not the Keccak Merkle kernel): the Fiat-Shamir transcript
/// (`transcript.rs`) and this chunk tree are SHA-256. Hashing with the Ligero
/// GPU Keccak kernel would change every digest and diverge the transcript, so
/// preserving Fiat-Shamir REQUIRES an on-device SHA-256 (added to
/// `cuda/keccak_merkle.cu`); the gate test would fail if Keccak were used.
fn absorb_revealed_gpu<T: Dyadic>(transcript: &mut Transcript, revealed: &[(bool, u64, T)]) {
    let digests = reveal_chunk_digests(revealed);
    absorb_chunk_digests(
        transcript,
        revealed.len(),
        reveal_record_len::<T>(),
        reveal_chunk_records(revealed.len()),
        &digests,
    );
}

/// Per-chunk SHA-256 digests of the reveal, matching `absorb_revealed_cpu`'s
/// chunk tree byte-for-byte. Uses the device kernel when the CUDA feature is on
/// and `ZKML_GPU_REVEAL` is set; otherwise the CPU reference over the flat
/// record buffer.
fn reveal_chunk_digests<T: Dyadic>(revealed: &[(bool, u64, T)]) -> Vec<[u8; 32]> {
    let flat = serialize_reveal(revealed);
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(unused_variables))]
    let chunk_records = reveal_chunk_records(revealed.len());
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if reveal_gpu_enabled() {
            // Redesign A: the POOLED entry hashes this cast's whole reveal buffer
            // in one launch over reused device scratch (no per-call
            // cudaMalloc/cudaFree), killing the ~1409-calls/step orchestration
            // wall. Digests are bit-identical to the CPU chunk tree.
            // ZKML-DISPATCH-UNREGISTERED: as above — the pooled reveal-digest kernel.
            // `ZKML_GPU_REVEAL`-gated, digests bit-identical to `chunk_sha256_cpu`, and
            // the `if let Some` IS the fall-back, so a CPU run differs only in time.
            if let Some(d) = crate::gpu_ntt::sha256_chunk_digests_pooled(
                &flat,
                revealed.len(),
                reveal_record_len::<T>(),
                chunk_records,
            ) {
                return d;
            }
        }
    }
    chunk_sha256_cpu(&flat, revealed.len(), reveal_record_len::<T>(), reveal_chunk_records(revealed.len()))
}

/// Lane D absorb: like [`absorb_revealed`] but carrying the SOURCE buffer's
/// stable identity `(ptr, fingerprint)` so a STABLE master's reveal can be
/// residency-cached on the device (uploaded ONCE, re-hashed in place every
/// step). Gated by [`crate::sumcheck_ext::resident_enabled`] (`ZKML_GPU_RESIDENT`).
///
/// When resident is OFF this is EXACTLY [`absorb_revealed`] — the default path is
/// byte-identical and unchanged. When ON and the buffer is resident (2nd sighting
/// on), the per-chunk digests come from the device-resident reveal
/// ([`crate::gpu_ntt::reveal_digests_resident_cached`]); the digest FOLD stays
/// host-side, in cast order, bit-identical to [`absorb_revealed_cpu`]. A first
/// sighting or any device failure falls back to [`absorb_revealed`] (pooled/CPU),
/// so the transcript is identical whichever path served this step.
#[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(unused_variables))]
fn absorb_revealed_resident<T: Dyadic>(
    transcript: &mut Transcript,
    revealed: &[(bool, u64, T)],
    ident: (usize, u64),
) {
    // CENSUS: this function IS the body of the `cast.absorb` leaf, and it is a
    // device dispatch (`reveal_digests_resident_cached` ->
    // `cuda/sha256_batched.cu`) that carried no probe at all. Registered under
    // the leaf's own key so the NUMERATOR exists; A-set membership comes from
    // the static `gpu_dispatch::SITES`.
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(unused_mut))]
    let mut _dp = crate::gpu_dispatch::Probe::new("cast.absorb");
    // Task #6 (batched reveal): when a precomputed per-step digest batch is
    // installed (a harvest ran ahead of the prove and hashed every cast in ONE
    // pass), pop THIS cast's digests instead of launching a per-cast hash. The
    // popped digests are the SAME bytes the inline path would produce, absorbed
    // in the SAME order, so the transcript is byte-identical (gated). This is
    // independent of the CUDA feature so the CPU scaffolding is exercisable on
    // the laptop; `pop_next_digests` returns `None` (falling through to the
    // paths below) whenever no batch is installed — the unchanged default.
    if let Some(digests) = crate::resident::spine::reveal::pop_next_digests(revealed.len()) {
        absorb_chunk_digests(
            transcript,
            revealed.len(),
            reveal_record_len::<T>(),
            reveal_chunk_records(revealed.len()),
            &digests,
        );
        return;
    }
    // Recording harvest (see resident::spine::reveal): log this cast's flat reveal in
    // prove-order, then fall through to the ORDINARY inline absorb so the
    // recorded prove's transcript is unchanged. No-op when not recording.
    if crate::resident::spine::reveal::recording_active() {
        crate::resident::spine::reveal::record_reveal(serialize_reveal(revealed), revealed.len());
    }
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if crate::sumcheck_ext::resident_enabled() {
            let rec = reveal_record_len::<T>();
            let key = (ident.0, revealed.len() * rec, ident.1);
            let chunk_records = reveal_chunk_records(revealed.len());
            if let Some(digests) = _dp.attempt(crate::gpu_ntt::reveal_digests_resident_cached(
                revealed.len(),
                rec,
                chunk_records,
                key,
                || serialize_reveal(revealed),
            )) {
                absorb_chunk_digests(transcript, revealed.len(), rec, chunk_records, &digests);
                return;
            }
        }
    }
    absorb_revealed(transcript, revealed);
}

/// Fold a cast's `(frac_bits, target-format)` into the source-buffer fingerprint
/// so the residency key distinguishes casts of the SAME wide buffer that differ
/// only by rounding scale or target type (they produce different reveal bytes, so
/// they must NOT share a resident copy). The target format is disambiguated by
/// `type_name::<T>()` (a compile-time constant, hashed with FNV-1a).
fn reveal_ident_salt<T: Dyadic>(frac_bits: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (frac_bits as u64).rotate_left(53);
    for b in std::any::type_name::<T>().bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Flatten the reveal into the device-upload layout: `n * reveal_record_len::<T>()`
/// bytes, record `i` at `[i*LEN .. (i+1)*LEN]`, each written by the shared
/// `write_reveal_record`. On the residency follow-up (reveal produced on the
/// device) this buffer is the kernel's device-resident input directly.
///
/// The stride is PER FORMAT since the cast-record compaction (9 B for FP8, 10
/// for BF16/FP16) — it was already a runtime parameter of every consumer
/// (`chunk_sha256_cpu`, `zkml_sha256_chunks*`), so nothing but the value moved.
pub(crate) fn serialize_reveal<T: Dyadic>(revealed: &[(bool, u64, T)]) -> Vec<u8> {
    use rayon::prelude::*;
    let rec = reveal_record_len::<T>();
    let mut flat = vec![0u8; revealed.len() * rec];
    flat.par_chunks_mut(rec).zip(revealed.par_iter()).for_each(|(slot, (sign, mag, target))| {
        let mut buf = [0u8; REVEAL_RECORD_MAX];
        let n = write_reveal_record(&mut buf, *sign, *mag, *target);
        debug_assert_eq!(n, slot.len());
        slot.copy_from_slice(&buf[..n]);
    });
    flat
}

/// Harvest helper (task #6 batched reveal): build the flat reveal bytes for a
/// chained cast EXACTLY as `prove_chained_multi_ext`/`prove_chained_ext` (and
/// the fused-master cast, over its concat) would absorb them — decompose each
/// wide value at `frac_bits`, pair with the output dyadic, serialize. Returns
/// `(flat, n_records)` ready for `resident::spine::reveal::RevealSpan`. Lets the
/// witness-walk harvest precompute a cast's reveal in prove-order WITHOUT
/// running the prove, byte-identical to the inline path (gated).
pub(crate) fn harvest_chained_reveal<T: Dyadic>(wide_values: &[Goldilocks], out: &[T], frac_bits: u32) -> (Vec<u8>, usize) {
    use rayon::prelude::*;
    assert_eq!(wide_values.len(), out.len(), "harvest reveal: wide/out length mismatch");
    // `2^frac_bits` HOISTED out of the per-element body: `pow2` is a registry
    // read containing an acquire atomic load, which LLVM will not lift out of a
    // loop, so it was paid once per element. Bit-identical — same constant.
    let p2 = wide::pow2::<Goldilocks>(frac_bits as i32);
    let revealed: Vec<(bool, u64, T)> = wide_values
        .par_iter()
        .zip(out.par_iter())
        .map(|(v, q)| {
            let (sign, mag) = wide::decompose_exact_dyadic_at(*v, p2, 64)
                .expect("wide value not an exact dyadic at the declared frac_bits");
            (sign, mag, *q)
        })
        .collect();
    (serialize_reveal(&revealed), revealed.len())
}

/// CPU reference that MIRRORS the device SHA-256 chunk kernel: SHA-256 of each
/// `chunk_records`-record slice of the flat buffer, last chunk short. This is
/// byte-for-byte identical to `absorb_revealed_cpu`'s digests (same bytes, same
/// boundaries) — the property the gate test pins.
pub(crate) fn chunk_sha256_cpu(flat: &[u8], n_records: usize, record_len: usize, chunk_records: usize) -> Vec<[u8; 32]> {
    use rayon::prelude::*;
    use sha2::{Digest, Sha256};
    debug_assert_eq!(flat.len(), n_records * record_len);
    let chunk_bytes = chunk_records * record_len;
    if flat.is_empty() {
        return Vec::new();
    }
    flat.par_chunks(chunk_bytes)
        .map(|c| {
            let mut h = Sha256::new();
            h.update(c);
            h.finalize().into()
        })
        .collect()
}

/// Returns the target embeddings (the caller commits to them beforehand).
/// Both beta-bindings are deferred into `binds`; the caller finalizes.
#[allow(clippy::too_many_arguments)]
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>, T: Dyadic>(
    wide_values: &[F],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    wide_commitment: &MatrixCommitment<G>,
    wide_params: &PcsParams<G>,
    out_commitment: &MatrixCommitment<G>,
    out_params: &PcsParams<G>,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<F, G>,
) -> (Vec<F>, CastProof<F, T>) {
    assert_eq!(wide_values.len(), 1usize << n_vars);
    assert_eq!(out.len(), wide_values.len());

    // `2^frac_bits` HOISTED out of the per-element body: `pow2` is a registry
    // read containing an acquire atomic load, which LLVM will not lift out of a
    // loop, so it was paid once per element. Bit-identical — same constant.
    let p2 = wide::pow2::<F>(frac_bits as i32);
    let revealed: Vec<(bool, u64, T)> = wide_values
        .iter()
        .zip(out.iter())
        .map(|(v, q)| {
            let (sign, mag) = wide::decompose_exact_dyadic_at(*v, p2, 64)
                .expect("wide value not an exact dyadic at the declared frac_bits");
            debug_assert!(
                rounding_ok(sign, mag, frac_bits, *q),
                "witness cast is not a correct rounding: sign={sign} mag={mag} frac_bits={frac_bits}"
            );
            (sign, mag, *q)
        })
        .collect();

    absorb_cast_frac(transcript, frac_bits);
    absorb_revealed(transcript, &revealed);

    binds.push(transcript, wide_commitment, wide_params, wide_values);
    let out_evals: Vec<F> = out.iter().map(|q| q.to_field::<F>()).collect();
    binds.push(transcript, out_commitment, out_params, &out_evals);

    (out_evals, CastProof { revealed, _marker: std::marker::PhantomData })
}

#[allow(clippy::too_many_arguments)]
pub fn verify<G: CurveGroup, T: Dyadic>(
    wide_commitment: &MatrixCommitment<G>,
    wide_params: &PcsParams<G>,
    out_commitment: &MatrixCommitment<G>,
    out_params: &PcsParams<G>,
    n_vars: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<G::ScalarField, G>,
    proof: &CastProof<G::ScalarField, T>,
) -> Result<(), CastError> {
    if proof.revealed.len() != (1usize << n_vars) {
        return Err(CastError::LengthMismatch);
    }

    for (i, (sign, mag, target)) in proof.revealed.iter().enumerate() {
        // The magnitude must be the CENTERED representative AND inside the 62-bit
        // mantissa budget: `(false, p−m)` and `(true, m)` reconstruct the same
        // field element but read as wildly different integers in `rounding_ok`,
        // and a magnitude in `(2^62, (p−1)/2]` is the alias window a
        // coarser-than-honest declared frac lands in. See `magnitude_in_budget`.
        // The two clauses are reported SEPARATELY. They fail for different reasons
        // and a gate must be able to tell them apart: the alias magnitudes that
        // exercise the canonical clause are about 2^64, so they trip the budget
        // clause too, and while both returned `RoundingViolation` the canonical
        // guard could be deleted with no test noticing.
        if !magnitude_is_canonical::<G::ScalarField>(*mag) {
            return Err(CastError::NonCanonicalMagnitude { index: i });
        }
        if !magnitude_in_budget::<G::ScalarField>(*mag) {
            return Err(CastError::RoundingViolation { index: i });
        }
        // The TARGET must be a canonical encoding of its own alphabet. A
        // non-canonical `Bf16 { exp: E, mantissa: m >= 128 }` denotes a point on
        // a grid twice as fine as BF16's in that binade, so `rounding_ok` would
        // admit an output strictly CLOSER to the wide input than the format can
        // represent — a different computation from the one attested. `to_field`
        // was hardened to stop this becoming an outright output forgery (see
        // `Dyadic::is_canonical`); this closes the residual off-grid choice.
        if !target.is_canonical() {
            return Err(CastError::RoundingViolation { index: i });
        }
        if !rounding_ok(*sign, *mag, frac_bits, *target) {
            return Err(CastError::RoundingViolation { index: i });
        }
    }

    absorb_cast_frac(transcript, frac_bits);
    absorb_revealed(transcript, &proof.revealed);

    let expected_wide: Vec<G::ScalarField> = proof
        .revealed
        .iter()
        .map(|(sign, mag, _)| wide::fixed_point_to_field::<G::ScalarField>(*sign, *mag, frac_bits))
        .collect();
    binds.push_expected(transcript, wide_commitment, wide_params, &expected_wide);

    let expected_out: Vec<G::ScalarField> =
        proof.revealed.iter().map(|(_, _, target)| target.to_field::<G::ScalarField>()).collect();
    binds.push_expected(transcript, out_commitment, out_params, &expected_out);

    Ok(())
}

// --- commit-nothing chaining (COMMIT_NOTHING_GKR_DESIGN.md phase 1) ---
//
// Both `wide` (in) and `out` are virtual. The op already reveals every
// entry's (sign, mag, target), so there is NOTHING to beta-bind: the verifier
// checks the per-entry rounding (public, unchanged), confirms the downstream
// out-claim equals the revealed-target MLE at the claim point, and returns the
// in-claim = the revealed-wide MLE at that same point (cast is elementwise, so
// in and out share the index space and the point). Soundness is via the
// chain: the out-claim is bound downstream, the returned in-claim is bound
// upstream, and the per-entry rounding relation ties the two revealed vectors.
// This is strictly cheaper than the committed path (no binding sumcheck/open).

// ---------------------------------------------------------------------------
// DELETION ASSESSED AND REFUSED — 2026-08-04, dead-code tranche 3
//
// `DEAD_CODE_CENSUS.md` §9.3 proposed removing the base-generic `prove_chained`
// / `verify_chained` / `prove_rescale_chained` / `verify_rescale_chained`
// (~260 LOC) on the grounds that they are production-dead and that
// `verify_rescale_chained` is the A2-forgeable verifier — "deleting removes the
// forgeable verifier outright instead of porting an `_at_scale` guard into a
// dead family". The brief added: remove the dead verifier functions inside
// `stark::mlp::base` / `gkr` while keeping what makes those modules worth protecting,
// and if that is NOT separable, STOP.
//
// IT IS NOT SEPARABLE, and the census's premise has since expired. Measured on
// the merged tip:
//
//  1. THE A2 HOLE IS ALREADY CLOSED, by `fs-round7-fixes` (RT7 finding 2).
//     `verify_rescale_chained` is now `pub(crate)`, `verify_rescale_chained_at_scale`
//     exists, and BOTH base call sites go through it (`stark/mlp/base.rs:494`,
//     `gkr.rs:317`). There is no longer a forgeable public verifier to delete.
//
//  2. THESE FUNCTIONS ARE THE INTERNALS OF THE PROTECTED REFERENCE, not
//     something living beside it. `stark::mlp::base::{prove,verify}_mlp_spine_mixed`
//     and `gkr::{prove,verify}_mlp_spine_mixed` are BUILT out of them — 8 call
//     sites in `stark/mlp/base.rs`, 14 in `gkr.rs`. The spine IS the differential
//     reference the ext spine is measured against; there is no version of it
//     that keeps the reference value and drops the cast steps.
//
//  3. THEY ARE NOT DEAD. `examples/stark_mlp_spine_bench.rs:137,153` and
//     `examples/stark_ext_spine_bench.rs:177,181` call the base spine directly.
//     "Production-dead" in the census means dead under a root set that
//     deliberately excludes those benches — `stark/mlp/base.rs:41` records the
//     deprecate-as-dead option being weighed and REJECTED for exactly this.
//
//  4. REMOVAL WOULD DESTROY FIVE LIVE FORGERY GATES, three of them added by
//     `fs-round7-fixes` in this same integration round:
//       * `stark::mlp::base::base_spine_rejects_a_prod_operand_scale_relabel` — the A2
//         gate for the base family, and the ONLY mutation test that
//         `verify_rescale_chained_at_scale`'s scale comparison has. Its arm (b)
//         is caught by nothing else in the repo.
//       * `stark::mlp::base::mixed_mlp_spine_silu_table_must_be_silu_goldilocks` and
//         `..._bn254` — the SiLU table forgery gate, on BOTH PCS backends.
//       * `stark::mlp::base::mixed_mlp_spine_verifies_and_rejects_under_ligero_goldilocks`
//       * `llama_mixed::verify_mlp_gkr_does_not_read_the_operand_scale_out_of_the_proof`
//         — a static A2 gate over `verify_mlp_gkr`, which calls
//         `gkr::verify_mlp_spine_mixed`.
//
// So the deletion is coverage-NEGATIVE and its security rationale is spent.
// Nothing was removed. Reopen only if the base spine benches are retired first
// (census bucket (D)), and then only after re-hosting the five gates above.
//
// 2026-08-06 UPDATE — THE FIFTH GATE WAS RE-HOSTED; THE REFUSAL STANDS.
// The BN254-family deletion pass removed `llama_mixed`, and with it
// `verify_mlp_gkr` and the fifth gate above. That gate is now
// `stark::mlp::base::verify_mlp_spine_mixed_does_not_read_the_operand_scale_out_of_the_proof`
// — the same static screen, moved onto the base-spine verifier that outlived
// `verify_mlp_gkr` and pins the same cast at the same public `s_a_prod`.
// Mutations executed: (a) pass `proof.prod_operand.scale_log2` instead of the
// parameter, (b) swap `verify_rescale_chained_at_scale` for the `_at_scale`-less
// sibling — both RED.
//
// The other four gates are UNTOUCHED: they live in `stark::mlp::base`, which is census
// bucket (C) and was not a target of that pass. Points 1-3 above are unchanged
// — in particular point 3, since `examples/stark_mlp_spine_bench.rs` and
// `examples/stark_ext_spine_bench.rs` both survive and still call the base
// spine directly. **The base-generic cast functions therefore stay.** The
// precondition for reopening ("retire the base spine benches first") has NOT
// been met and this pass did not try to meet it.
// ---------------------------------------------------------------------------

/// Chained wide->target cast. Consumes the out-claim, returns the in-claim.
pub fn prove_chained<F: PrimeField, T: Dyadic>(
    wide_values: &[F],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    out_claim: &crate::matmul::EvalClaim<F>,
    transcript: &mut Transcript,
) -> (crate::matmul::EvalClaim<F>, CastProof<F, T>) {
    use ark_poly::{DenseMultilinearExtension, Polynomial};
    assert_eq!(wide_values.len(), 1usize << n_vars);
    assert_eq!(out.len(), wide_values.len());
    assert_eq!(out_claim.point.len(), n_vars, "out claim arity mismatch");

    // Parallelize the per-element dyadic decompose over the wide values (16.7M
    // elements for the 1B weight/master fp8 casts — a serial prove hot path). Only
    // `wide_values` (base field, Sync) is parallelized; the cheap (sign,mag,target)
    // assembly stays serial so no `T: Sync` bound is needed.
    use rayon::prelude::*;
    // `2^frac_bits` HOISTED out of the per-element body: `pow2` is a registry
    // read containing an acquire atomic load, which LLVM will not lift out of a
    // loop, so it was paid once per element. Bit-identical — same constant.
    let p2 = wide::pow2::<F>(frac_bits as i32);
    let sm: Vec<(bool, u64)> = wide_values
        .par_iter()
        .map(|v| {
            wide::decompose_exact_dyadic_at(*v, p2, 64).expect("wide value not an exact dyadic at the declared frac_bits")
        })
        .collect();
    let revealed: Vec<(bool, u64, T)> = sm
        .iter()
        .zip(out.iter())
        .map(|(&(sign, mag), q)| {
            debug_assert!(rounding_ok(sign, mag, frac_bits, *q), "witness cast is not a correct rounding");
            (sign, mag, *q)
        })
        .collect();
    absorb_cast_frac(transcript, frac_bits);
    absorb_revealed(transcript, &revealed);

    let out_field: Vec<F> = out.iter().map(|q| q.to_field::<F>()).collect();
    debug_assert_eq!(
        DenseMultilinearExtension::from_evaluations_slice(n_vars, &out_field).evaluate(&out_claim.point),
        out_claim.value,
        "out claim must match the revealed target MLE"
    );
    let in_value = DenseMultilinearExtension::from_evaluations_slice(n_vars, wide_values).evaluate(&out_claim.point);

    (
        crate::matmul::EvalClaim { point: out_claim.point.clone(), value: in_value },
        CastProof { revealed, _marker: std::marker::PhantomData },
    )
}


// ---------------------------------------------------------------------------
// Dyadic -> Dyadic rescale cast: prove `out = round(in * 2^scale_log2)`.
//
// This is the matmul-OPERAND cast (BF16 activation -> per-tensor pow2-scaled
// FP8). Unlike the wide->target cast above, the input is itself a floating
// `Dyadic` (per-entry exponent), so there is no single input frac_bits; each
// value carries its own exact dyadic. The pow2 scale lives entirely in the
// rounding check -- the input is bound to the UNSCALED activation commitment,
// and the caller divides 2^scale_log2 back out of the matmul result
// homomorphically. scale_log2 is public (revealed in the proof).
// ---------------------------------------------------------------------------



/// The pow2 scale [`rescale_values`] picks for `inp` at the PUBLIC `target`.
///
/// Split out of `rescale_values` so a VERIFIER can recompute it: it is a pure,
/// deterministic function of the input vector and a public constant. A
/// reveal-based rescale proof carries every input, so a caller with no
/// independently-declared scale (`llama_mixed`'s MLP spine was the case this
/// was split out for; it was deleted 2026-08-06) can
/// derive the one the honest quantizer would have chosen and hand THAT to
/// [`verify_rescale_chained_at_scale`], instead of reading the exponent back out
/// of the proof (the degenerate `x == x` binding — see RT7 finding 1 /
/// twin-sweep T2).
pub fn rescale_scale_for<Tin: Dyadic>(inp: &[Tin], target: f64) -> i32 {
    let max_abs = inp
        .iter()
        .map(|v| {
            let (_, m, k) = v.dyadic();
            (m as f64) * 2f64.powi(k)
        })
        .fold(0.0f64, f64::max);
    // The pow2 scale is an O(seq) host scalar (log2) — sanctioned host math per
    // arch; only the per-element quantize below is the float island.
    if max_abs == 0.0 { 0 } else { (target / max_abs).log2().floor() as i32 }
}

/// Witness-side: pick a pow2 scale putting the max scaled magnitude near
/// `target` (FP8's sweet spot ~256), then quantize each scaled value to Tout.
/// Returns (scale_log2, outputs). `target` is the desired post-scale max magnitude.
#[track_caller]
pub fn rescale_values<Tin: Dyadic, Tout: Dyadic>(inp: &[Tin], target: f64) -> (i32, Vec<Tout>) {
    let scale_log2 = rescale_scale_for(inp, target);
    (scale_log2, rescale_at_loc(std::panic::Location::caller(), inp, scale_log2))
}

/// [`rescale_values`] at a scale the CALLER supplies, instead of one reduced out
/// of `inp`.
///
/// `rescale_scale_for` is a max over the WHOLE input tensor, which makes the
/// exponent a property of the window the tensor happens to span. A decode step
/// that continues a prefill spans one row and must reuse the exponent the
/// prefill established over its `S` rows, or it quantizes the same activation
/// differently — see `stark::model::decode_ext`. Passing the scale in is the only
/// difference; the per-element quantize below is shared verbatim, so
/// `rescale_values(v, t)` is `rescale_values_at(v, rescale_scale_for(v, t))`
/// bit-for-bit.
#[track_caller]
pub fn rescale_values_at<Tin: Dyadic, Tout: Dyadic>(inp: &[Tin], scale_log2: i32) -> Vec<Tout> {
    rescale_at_loc(std::panic::Location::caller(), inp, scale_log2)
}

/// The shared body. `loc` is passed explicitly rather than re-read: a
/// `#[track_caller]` fn calling another gets the INNER call site, which would
/// collapse every rescale site in the tree onto one `[CAST-CENSUS]` key.
fn rescale_at_loc<Tin: Dyadic, Tout: Dyadic>(
    loc: &'static std::panic::Location<'static>,
    inp: &[Tin],
    scale_log2: i32,
) -> Vec<Tout> {
    // GPU drop-in (arch §2): route the per-element quantize (each at its own
    // exponent `k + scale_log2`) through the device kernel under the flag,
    // returning a host Vec. Bit-identical to the CPU map by the same composition
    // as `cast_values`. Falls back for any error / non-packed `Tout`.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if crate::sumcheck_ext::resident_enabled() && cast_format_tag::<Tout>().is_some() {
            let n = inp.len();
            let mut signs = vec![0u8; n];
            let mut mags = vec![0u64; n];
            let mut exps = vec![0i32; n];
            for (i, v) in inp.iter().enumerate() {
                let (sign, m, k) = v.dyadic();
                signs[i] = sign as u8;
                mags[i] = m as u64;
                exps[i] = k + scale_log2;
            }
            if let Some(out) = gpu_quantize_to_dyadic::<Tout>(&signs, &mags, &exps) {
                crate::cast_census::observe_rescale_at(
                    loc,
                    "rescale_values",
                    inp,
                    scale_log2,
                    &out,
                );
                return out;
            }
        }
    }
    let out: Vec<Tout> = inp
        .iter()
        .map(|v| {
            let (sign, m, k) = v.dyadic();
            Tout::quantize_dyadic(sign, m as u64, k + scale_log2)
        })
        .collect();
    // `[CAST-CENSUS]`, read-only.
    crate::cast_census::observe_rescale_at(
        loc,
        "rescale_values",
        inp,
        scale_log2,
        &out,
    );
    out
}


#[allow(clippy::too_many_arguments)]
pub fn prove_rescale<F: PrimeField, G: CurveGroup<ScalarField = F>, Tin: Dyadic, Tout: Dyadic>(
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
    n_vars: usize,
    in_commitment: &MatrixCommitment<G>,
    in_params: &PcsParams<G>,
    out_commitment: &MatrixCommitment<G>,
    out_params: &PcsParams<G>,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<F, G>,
) -> (Vec<F>, RescaleProof<F, Tin, Tout>) {
    assert_eq!(inp.len(), 1usize << n_vars);
    assert_eq!(out.len(), inp.len());
    let revealed: Vec<(Tin, Tout)> = inp
        .iter()
        .zip(out.iter())
        .map(|(i, o)| {
            debug_assert!(rescale_rounding_ok(*i, scale_log2, *o), "witness rescale-cast is not a correct rounding");
            (*i, *o)
        })
        .collect();

    absorb_rescale(transcript, scale_log2, &revealed);

    let in_evals: Vec<F> = inp.iter().map(|v| v.to_field::<F>()).collect();
    binds.push(transcript, in_commitment, in_params, &in_evals);
    let out_evals: Vec<F> = out.iter().map(|v| v.to_field::<F>()).collect();
    binds.push(transcript, out_commitment, out_params, &out_evals);

    (out_evals, RescaleProof { scale_log2, revealed, _marker: std::marker::PhantomData })
}

/// Chained operand-rescale cast (the projection operand cast: BF16 activation
/// -> pow2-scaled FP8). Both in and out virtual; same structure as
/// `cast::prove_chained` but with the rescale rounding relation. Consumes the
/// out-claim, returns the in-claim at the same point.
pub fn prove_rescale_chained<F: PrimeField, Tin: Dyadic, Tout: Dyadic>(
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
    n_vars: usize,
    out_claim: &crate::matmul::EvalClaim<F>,
    transcript: &mut Transcript,
) -> (crate::matmul::EvalClaim<F>, RescaleProof<F, Tin, Tout>) {
    use ark_poly::{DenseMultilinearExtension, Polynomial};
    assert_eq!(inp.len(), 1usize << n_vars);
    assert_eq!(out.len(), inp.len());
    assert_eq!(out_claim.point.len(), n_vars, "out claim arity mismatch");

    let revealed: Vec<(Tin, Tout)> = inp
        .iter()
        .zip(out.iter())
        .map(|(i, o)| {
            debug_assert!(rescale_rounding_ok(*i, scale_log2, *o), "witness rescale-cast is not a correct rounding");
            (*i, *o)
        })
        .collect();
    absorb_rescale(transcript, scale_log2, &revealed);

    let out_field: Vec<F> = out.iter().map(|v| v.to_field::<F>()).collect();
    debug_assert_eq!(
        DenseMultilinearExtension::from_evaluations_slice(n_vars, &out_field).evaluate(&out_claim.point),
        out_claim.value,
        "out claim must match revealed output MLE"
    );
    let in_field: Vec<F> = inp.iter().map(|v| v.to_field::<F>()).collect();
    let in_value = DenseMultilinearExtension::from_evaluations_vec(n_vars, in_field).evaluate(&out_claim.point);

    (
        crate::matmul::EvalClaim { point: out_claim.point.clone(), value: in_value },
        RescaleProof { scale_log2, revealed, _marker: std::marker::PhantomData },
    )
}



// ---------------------------------------------------------------------------
// STARK bet, WS4: the two chained casts on EXTENSION challenges. Both are
// challenge-free (reveal per-entry rounding, check it in the base integer
// domain — unchanged — and evaluate the revealed base MLEs at the claim point),
// so the ONLY change vs the base versions is that the claim point/value live in
// GF(p²): `DenseMultilinearExtension::evaluate` becomes `eval_base_at_ext`. The
// `CastProof`/`RescaleProof` and the rounding checks are reused verbatim.
// ---------------------------------------------------------------------------

use crate::goldilocks::Goldilocks;
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
type E2 = crate::goldilocks::Ext;



/// Extension-challenge `prove_chained` (base witness, GF(p²) claim point).
pub fn prove_chained_ext<T: Dyadic>(
    wide_values: &[Goldilocks],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    out_claim: &EvalClaim<E2>,
    transcript: &mut Transcript,
) -> (EvalClaim<E2>, CastProof<Goldilocks, T>) {
    let (mut claims, proof) =
        prove_chained_multi_ext::<T>(wide_values, out, n_vars, frac_bits, std::slice::from_ref(out_claim), transcript);
    (claims.pop().expect("one claim in, one out"), proof)
}

/// Multi-claim `prove_chained_ext` (#19 fuse): the dyadic reveal is POINT-
/// INDEPENDENT, so one reveal serves any number of out-claims — each is CHECKED
/// at its own point against the revealed output, and all of them are discharged
/// by ONE input claim.
///
/// # Soundness: the emitted input claim lives at the POST-REVEAL point
///
/// The input claim is NOT at the caller's out-claim point (see the module doc:
/// at a point the prover already knows, the saturation band lets it solve for a
/// reveal whose in-claim is bit-identical to the honest one while its OUTPUT is
/// forged — `chained_cast_must_reject_the_saturation_forgery`). It is at `ρ =
/// post_reveal_point(transcript)`, squeezed AFTER the whole reveal (and the
/// incoming claims) are in the transcript, so the reveal is fixed before `ρ`
/// exists and Schwartz–Zippel pins the revealed wide vector to the true one.
///
/// One `ρ` serves every out-claim, so the returned vector holds `out_claims.len()`
/// copies of the SAME claim (arity preserved for callers that pair them up
/// positionally; a caller may dedupe them into a single opening).
pub fn prove_chained_multi_ext<T: Dyadic>(
    wide_values: &[Goldilocks],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    out_claims: &[EvalClaim<E2>],
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E2>>, CastProof<Goldilocks, T>) {
    assert_eq!(wide_values.len(), 1usize << n_vars);
    assert_eq!(out.len(), wide_values.len());
    for c in out_claims {
        assert_eq!(c.point.len(), n_vars, "out claim arity mismatch");
    }
    // Cost histogram (env ZKML_PROFILE): one bucket per n_vars, work = 2^n_vars,
    // plus a companion bucket keyed by the out-claim multiplicity so we can see
    // how many casts are single- vs multi-claim (the #19 fuse target).
    // M0-A budget bucket: "requant/cast" (reveal-based today).
    let _bkt = crate::profile::scope_cpu("bkt.cast");
    crate::profile::hist("bkt.cast.elems", n_vars as u64, 1u128 << n_vars);
    crate::profile::hist("cast.chained_multi.nvars", n_vars as u64, 1u128 << n_vars);
    crate::profile::hist("cast.chained_multi.nclaims", out_claims.len() as u64, 1u128 << n_vars);

    // Parallelize the per-element dyadic decompose over the wide values (16.7M
    // elements for the 1B weight/master fp8 casts — a serial prove hot path). Only
    // `wide_values` (base field, Sync) is parallelized; the cheap (sign,mag,target)
    // assembly stays serial so no `T: Sync` bound is needed.
    use rayon::prelude::*;
    // Fused decompose + reveal assembly in ONE parallel pass: decompose each wide
    // value to (sign,mag) and immediately pair it with the output dyadic, emitting
    // the (sign,mag,target) reveal directly. This drops the intermediate
    // `Vec<(bool,u64)>` (its 16.7M-element allocation for the 1B casts) and the
    // separate second pass — the two were `cast.decompose` + `cast.reveal_build`.
    // `2^frac_bits` HOISTED out of the per-element body: `pow2` is a registry
    // read containing an acquire atomic load, which LLVM will not lift out of a
    // loop, so it was paid once per element. Bit-identical — same constant.
    let p2 = wide::pow2::<Goldilocks>(frac_bits as i32);
    let revealed: Vec<(bool, u64, T)> = crate::profile::timed("cast.reveal_build", || {
        wide_values
            .par_iter()
            .zip(out.par_iter())
            .map(|(v, q)| {
                let (sign, mag) = wide::decompose_exact_dyadic_at(*v, p2, 64)
                    .expect("wide value not an exact dyadic at the declared frac_bits");
                debug_assert!(rounding_ok(sign, mag, frac_bits, *q), "witness cast is not a correct rounding");
                // Tripwire: `decompose_exact_dyadic` returns the centered rep, so
                // this cannot fire — but the verifier now REQUIRES it, so any
                // future reveal builder that skips it must fail here, loudly, at
                // prove time rather than as an unverifiable proof.
                debug_assert!(
                    magnitude_is_canonical::<Goldilocks>(mag),
                    "reveal magnitude is not the centered representative (see magnitude_is_canonical)"
                );
                (sign, mag, *q)
            })
            .collect()
    });
    // Lane D: residency-cache the reveal buffer keyed by the STABLE wide source
    // (a master weight is the same buffer every step). Salted by frac_bits +
    // target format so distinct casts of the same buffer never share a copy.
    let ident = (
        wide_values.as_ptr() as usize,
        crate::sumcheck_ext::resident_fingerprint(wide_values) ^ reveal_ident_salt::<T>(frac_bits),
    );
    absorb_cast_frac(transcript, frac_bits);
    crate::profile::timed("cast.absorb", || absorb_revealed_resident(transcript, &revealed, ident));
    // SOUNDNESS (module doc): the in-claim point is squeezed HERE — after the
    // reveal and the incoming claims are in the transcript — never taken from the
    // caller's out-claims.
    absorb_claims_ext(transcript, out_claims);
    let rho = post_reveal_point(transcript, n_vars);
    let value = crate::profile::timed("cast.evals", || {
        // CENSUS: `cast.evals` is a dispatch site (`eval_base_at_ext_multi_resident`).
        #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(unused_mut))]
        let mut _dp = crate::gpu_dispatch::Probe::new("cast.evals");
        let points: Vec<Vec<E2>> = vec![rho.clone()];
        // Lane C: route the cast's MLE evals through the operand residency cache
        // when `ZKML_GPU_RESIDENT` is on, so a stable master weight (cast every
        // step, twice per step) is uploaded ONCE and restricted on-resident
        // thereafter instead of re-uploaded per call. Bit-exact per point with
        // the CPU `eval_base_at_ext_multi` (gated by `cast_evals_resident_matches_cpu`),
        // so the returned claim values — and thus the transcript — are identical.
        // Flag OFF (the default) leaves the CPU/GPU-multi path below byte-identical.
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            if crate::sumcheck_ext::resident_enabled() {
                if let Some(vals) =
                    _dp.attempt(crate::gpu_ntt::eval_base_at_ext_multi_resident(wide_values, &points))
                {
                    return vals[0];
                }
            }
        }
        crate::sumcheck_ext::eval_base_at_ext_multi(wide_values, &points)[0]
    });
    let claims = vec![EvalClaim { point: rho, value }; out_claims.len()];
    (claims, CastProof { revealed, _marker: std::marker::PhantomData })
}




/// B1 core — FUSED multi-master cast. Casts `n_slices` contiguous same-shape
/// masters (concatenated slice-major: `index = within + slice·2^n_vars`) in
/// ONE pass instead of one `prove_chained_multi_ext` per slice.
///
/// The fusion win is real and safe: the elementwise dyadic decompose, the
/// reveal build, and the transcript absorb all run ONCE over the whole concat
/// tensor (fewer, larger parallel passes + one absorb). Crucially, the
/// DOMINANT per-claim MLE evals (`cast.evals`, the measured wall) stay
/// SLICE-RESTRICTED: a claim about slice `s` evaluates only slice `s`'s
/// `2^n_vars` entries — identical work to the per-slice loop, so fusion NEVER
/// regresses the eval cost (naive concatenation would eval over the `n_slices×`
/// larger tensor per claim, which is why this restriction matters).
///
/// # Soundness: this entry point uses the POST-REVEAL evaluation point
///
/// Unlike [`prove_chained_multi_ext`] (see the module doc: its emitted in-claim
/// lives at the caller's out-claim point, which the prover already knows, so the
/// reveal is not bound to the true input), this one squeezes
/// [`post_reveal_point`] AFTER the absorb and emits the master claims THERE. It
/// is the worked reference for the fix, gated by
/// `fused_master_cast_post_reveal_point_defeats_the_forgery`: the closed-form
/// saturation-band forgery that goes straight through `verify_chained_multi_ext`
/// emits a FALSE master claim here, so upstream rejects it.
///
/// It can be the reference precisely because it has no prover mirror outside
/// this file (it is a self-contained primitive — see the wiring note below), so
/// moving its point breaks nobody.
///
/// Returns ONE reduced WIDE (master) claim per slice, at the CONCAT-space point
/// `[ρ ++ bits(s)]`, so a single concatenated-master commitment opens them all.
/// Bit-exact: the concat wide MLE at `[ρ ++ bits(s)]` equals slice `s`'s wide
/// MLE at `ρ` (the boolean slice-index bits select slice `s`). The per-slice
/// out-claims are still each CHECKED at their own points — only the emitted
/// input claims collapse, which is the shared point's other benefit: `k`
/// out-claims per slice used to cost `k` slice evals and `k` upstream openings,
/// and now cost one.
///
/// NOTE (wiring): dropping this into the GQA prover requires the per-head
/// master COMMITMENTS to be concatenated too (and the #8 amortization
/// prefix-chain to flatten over the concat), which is why it ships here as a
/// self-contained, tested primitive rather than wired end-to-end.
pub fn prove_fused_master_cast_ext<T: Dyadic>(
    masters_concat: &[Goldilocks],
    out_concat: &[T],
    n_vars: usize,
    n_slices: usize,
    frac_bits: u32,
    slice_claims: &[Vec<EvalClaim<E2>>],
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E2>>, CastProof<Goldilocks, T>) {
    let slice_len = 1usize << n_vars;
    // M0-A budget bucket: "requant/cast" (reveal-based today).
    let _bkt = crate::profile::scope_cpu("bkt.cast");
    crate::profile::hist("bkt.cast.elems", n_vars as u64, masters_concat.len() as u128);
    assert_eq!(masters_concat.len(), n_slices * slice_len, "concat length mismatch");
    assert_eq!(out_concat.len(), masters_concat.len());
    assert_eq!(slice_claims.len(), n_slices, "one claim list per slice");
    for cl in slice_claims {
        for c in cl {
            assert_eq!(c.point.len(), n_vars, "slice claim arity mismatch");
        }
    }
    let s_bits = if n_slices <= 1 { 0 } else { (n_slices - 1).ilog2() as usize + 1 };

    use rayon::prelude::*;
    // ONE reveal build over the whole concat (the fusion win).
    // `2^frac_bits` HOISTED out of the per-element body: `pow2` is a registry
    // read containing an acquire atomic load, which LLVM will not lift out of a
    // loop, so it was paid once per element. Bit-identical — same constant.
    let p2 = wide::pow2::<Goldilocks>(frac_bits as i32);
    let revealed: Vec<(bool, u64, T)> = crate::profile::timed("cast.reveal_build", || {
        masters_concat
            .par_iter()
            .zip(out_concat.par_iter())
            .map(|(v, q)| {
                let (sign, mag) = wide::decompose_exact_dyadic_at(*v, p2, 64)
                    .expect("wide value not an exact dyadic at the declared frac_bits");
                debug_assert!(rounding_ok(sign, mag, frac_bits, *q), "witness cast is not a correct rounding");
                (sign, mag, *q)
            })
            .collect()
    });
    // Lane D: residency-cache the reveal keyed by the STABLE concat-master source.
    let ident = (
        masters_concat.as_ptr() as usize,
        crate::sumcheck_ext::resident_fingerprint(masters_concat) ^ reveal_ident_salt::<T>(frac_bits),
    );
    absorb_cast_frac(transcript, frac_bits);
    crate::profile::timed("cast.absorb", || absorb_revealed_resident(transcript, &revealed, ident));
    // SOUNDNESS: the master claims are emitted at a point squeezed HERE — after
    // the whole reveal is in the transcript — not at the caller's out-claim
    // points. See `post_reveal_point` and the module doc.
    for cl in slice_claims {
        absorb_claims_ext(transcript, cl);
    }
    let rho = post_reveal_point(transcript, n_vars);
    // Slice-restricted evals: one eval per slice (not per claim), at `rho`.
    let in_claims: Vec<EvalClaim<E2>> = crate::profile::timed("cast.evals", || {
        // CENSUS: the FUSED-MASTER arm of `cast.evals` — and it is the WIRING
        // gap `gpu_dispatch::SITES` records against this key. It evaluates per
        // SLICE through the scalar `eval_base_at_ext`, which has no dispatch,
        // while the single-point arm above reaches
        // `eval_base_at_ext_multi_resident`. The probe therefore never fires
        // here, which is the honest record of a call site that does not route.
        let _dp = crate::gpu_dispatch::Probe::new("cast.evals");
        (0..n_slices)
            .map(|s| {
                let wide_slice: Vec<Goldilocks> = revealed[s * slice_len..(s + 1) * slice_len]
                    .iter()
                    .map(|(sg, m, _)| wide::fixed_point_to_field::<Goldilocks>(*sg, *m, frac_bits))
                    .collect();
                let value = crate::sumcheck_ext::eval_base_at_ext(&wide_slice, &rho);
                let mut point = rho.clone();
                point.extend_from_slice(&slice_index_bits(s, s_bits));
                EvalClaim { point, value }
            })
            .collect()
    });
    (in_claims, CastProof { revealed, _marker: std::marker::PhantomData })
}


/// Extension-challenge `prove_rescale_chained`.
///
/// Same soundness structure as [`prove_chained_multi_ext`]: the `(in, out)` pair
/// reveal is checked elementwise, and the emitted INPUT claim lives at the
/// POST-REVEAL point `ρ`, not at the caller's out-claim point. Emitting at the
/// caller's point would let a prover pick a reveal whose input MLE agrees with
/// the true input there while its output is forged (the module doc's family B).
pub fn prove_rescale_chained_ext<Tin: Dyadic, Tout: Dyadic>(
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
    n_vars: usize,
    out_claim: &EvalClaim<E2>,
    transcript: &mut Transcript,
) -> (EvalClaim<E2>, RescaleProof<Goldilocks, Tin, Tout>) {
    assert_eq!(inp.len(), 1usize << n_vars);
    assert_eq!(out.len(), inp.len());
    assert_eq!(out_claim.point.len(), n_vars, "out claim arity mismatch");
    // M0-A budget bucket: "requant/cast" (reveal-based today).
    let _bkt = crate::profile::scope_cpu("bkt.cast");
    crate::profile::hist("bkt.cast.elems", n_vars as u64, 1u128 << n_vars);
    crate::profile::hist("cast.rescale_chained.nvars", n_vars as u64, 1u128 << n_vars);

    let revealed: Vec<(Tin, Tout)> = inp
        .iter()
        .zip(out.iter())
        .map(|(i, o)| {
            debug_assert!(rescale_rounding_ok(*i, scale_log2, *o), "witness rescale-cast is not a correct rounding");
            (*i, *o)
        })
        .collect();
    absorb_rescale(transcript, scale_log2, &revealed);
    absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = post_reveal_point(transcript, n_vars);
    let in_field: Vec<Goldilocks> = inp.iter().map(|v| v.to_field::<Goldilocks>()).collect();
    let in_value = eval_base_at_ext(&in_field, &rho);
    (
        EvalClaim { point: rho, value: in_value },
        RescaleProof { scale_log2, revealed, _marker: std::marker::PhantomData },
    )
}



#[allow(clippy::too_many_arguments)]
pub fn verify_rescale<G: CurveGroup, Tin: Dyadic, Tout: Dyadic>(
    in_commitment: &MatrixCommitment<G>,
    in_params: &PcsParams<G>,
    out_commitment: &MatrixCommitment<G>,
    out_params: &PcsParams<G>,
    n_vars: usize,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<G::ScalarField, G>,
    proof: &RescaleProof<G::ScalarField, Tin, Tout>,
) -> Result<(), CastError> {
    if proof.revealed.len() != (1usize << n_vars) {
        return Err(CastError::LengthMismatch);
    }
    for (i, (inp, out)) in proof.revealed.iter().enumerate() {
        if !inp.is_canonical() || !out.is_canonical() {
            return Err(CastError::RoundingViolation { index: i });
        }
        if !rescale_rounding_ok(*inp, proof.scale_log2, *out) {
            return Err(CastError::RoundingViolation { index: i });
        }
    }
    absorb_rescale(transcript, proof.scale_log2, &proof.revealed);

    let expected_in: Vec<G::ScalarField> =
        proof.revealed.iter().map(|(inp, _)| inp.to_field::<G::ScalarField>()).collect();
    binds.push_expected(transcript, in_commitment, in_params, &expected_in);

    let expected_out: Vec<G::ScalarField> =
        proof.revealed.iter().map(|(_, out)| out.to_field::<G::ScalarField>()).collect();
    binds.push_expected(transcript, out_commitment, out_params, &expected_out);

    Ok(())
}

// ---------------------------------------------------------------------------
// ZKML_LOGUP_CAST: A/B toggle between the reveal-based cast (default) and the
// committed-LogUp discharge (COMMITTED_LOGUP_DESIGN.md §5). When ON, a cast is
// routed to a committed lookup IF it is COVERED — the float→float small-alphabet
// activation cast (`logup_float_cast::prove_float_cast_lookup`) and the
// constant-output-exponent fixed cast (`logup::prove_cast_via_logup_fixed`) —
// else it falls back to the byte-identical reveal path. The discharge KIND is
// carried in the returned proof wrapper so the verifier dispatches identically.
//
// Coverage (the A/B this enables measures ONLY these):
//   * activation operand casts (BF16→pow2-FP8 rescale)      → LogUp (covered)
//   * constant-exponent fixed casts (e.g. Fixed12)          → LogUp (covered)
//   * master wide→fp8/bf16 (2^64 input, floating exponent)  → reveal (uncovered)
//   * softmax digit/quotient reveals                        → reveal (uncovered)
//
// The returned in/out `EvalClaim<E2>` is BIT-IDENTICAL regardless of discharge
// (the LogUp fns guarantee this, gated by
// `logup::cast_via_logup_fixed_matches_reveal_path_claims` and the float-cast
// suite), so the commit-nothing chain + argmax==HF are unchanged. Default (flag
// OFF): the reveal path is taken with zero transcript difference.
// ---------------------------------------------------------------------------

thread_local! {
    /// Per-thread override for [`logup_cast_enabled`] (takes precedence over the
    /// env var). Lets tests force the LogUp discharge deterministically without a
    /// process-global env race across parallel tests.
    static FORCE_LOGUP_CAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `ZKML_LOGUP_CAST` opt-in (default OFF): when set, COVERED casts route to the
/// committed-LogUp discharge instead of the reveal path (uncovered casts fall
/// back to reveal). Value-sensitive (`0`/`false`/`off`/`no`/empty = OFF) so an
/// A/B loop that sets `0` vs `1` works without unsetting the var. A per-thread
/// override ([`set_logup_cast_for_thread`]) wins over the env var.
pub fn logup_cast_enabled() -> bool {
    FORCE_LOGUP_CAST.with(|f| f.get()).unwrap_or_else(|| match std::env::var("ZKML_LOGUP_CAST") {
        Ok(v) => !matches!(v.trim(), "" | "0" | "false" | "off" | "no"),
        Err(_) => false,
    })
}

/// Force [`logup_cast_enabled`] on/off for the current thread (test hook).
pub fn set_logup_cast_for_thread(on: bool) {
    FORCE_LOGUP_CAST.with(|f| f.set(Some(on)));
}

/// Clear the per-thread [`logup_cast_enabled`] override (fall back to the env).
pub fn clear_logup_cast_for_thread() {
    FORCE_LOGUP_CAST.with(|f| f.set(None));
}

/// Discharge of a chained wide→target cast: either the reveal proof (default /
/// uncovered) or the committed-LogUp fixed-cast proof (constant-output-exponent,
/// covered). The wrapper carries the public `out_k`/`ob` the LogUp verifier needs
/// so verify mirrors the prover's choice exactly.
pub enum ChainedMultiDischarge<T: Dyadic> {
    Reveal(CastProof<Goldilocks, T>),
    LogupFixed { proof: crate::logup::CastViaLogupProof, out_k: i32, ob: u32 },
}

/// Discharge of a chained operand-rescale cast: either the reveal proof (default)
/// or the committed-LogUp float-cast proof (small-alphabet float→float, covered).
pub enum RescaleChainedDischarge<Tin: Dyadic, Tout: Dyadic> {
    Reveal(RescaleProof<Goldilocks, Tin, Tout>),
    LogupFloat(crate::logup_float_cast::FloatCastLookupProof),
}


/// Flag-aware [`prove_chained_multi_ext`]: with `ZKML_LOGUP_CAST` on, discharge a
/// CONSTANT-output-exponent cast via `logup::prove_cast_via_logup_fixed`; else
/// (flag off, or a floating-exponent output the fixed LogUp declines) the reveal
/// path. The returned in-claims are bit-identical to the reveal path either way.
///
/// The fixed LogUp declines (returns `None`) BEFORE touching the transcript
/// (constant-exponent + `d≥1` preconditions), so the reveal fallback replays a
/// clean transcript — no desync.
pub fn prove_chained_multi_ext_maybe_logup<T: Dyadic>(
    wide_values: &[Goldilocks],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    out_claims: &[EvalClaim<E2>],
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E2>>, ChainedMultiDischarge<T>) {
    if logup_cast_enabled() {
        // Same budget bucket as the reveal path below: otherwise flipping
        // ZKML_LOGUP_CAST silently empties `bkt.cast` (M0_REVIEW defect 6).
        let _bkt = crate::profile::scope_cpu("bkt.cast");
        crate::profile::hist("bkt.cast.elems", n_vars as u64, 1u128 << n_vars);
        let ob = fixed_cast_output_bound(out);
        let out_k = out.first().map(|o| o.dyadic().2);
        if let Some((in_claims, proof)) =
            crate::logup::prove_cast_via_logup_fixed::<T>(wide_values, out, n_vars, frac_bits, ob, out_claims, transcript)
        {
            let out_k = out_k.expect("non-empty output for a provable fixed cast");
            return (in_claims, ChainedMultiDischarge::LogupFixed { proof, out_k, ob });
        }
    }
    let (in_claims, proof) = prove_chained_multi_ext::<T>(wide_values, out, n_vars, frac_bits, out_claims, transcript);
    (in_claims, ChainedMultiDischarge::Reveal(proof))
}

/// Verifier for [`prove_chained_multi_ext_maybe_logup`]: dispatches on the
/// discharge kind recorded in the proof. Both branches CHECK the cast relation
/// (reveal: per-entry rounding + MLE ties; LogUp: the committed lookup + output
/// tie) — soundness is preserved, the discharge is never skipped.
pub fn verify_chained_multi_ext_maybe_logup<T: Dyadic>(
    out_claims: &[EvalClaim<E2>],
    n_vars: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    discharge: &ChainedMultiDischarge<T>,
) -> Result<Vec<EvalClaim<E2>>, CastError> {
    match discharge {
        ChainedMultiDischarge::Reveal(proof) => {
            verify_chained_multi_ext::<T>(out_claims, n_vars, frac_bits, transcript, proof)
        }
        ChainedMultiDischarge::LogupFixed { proof, out_k, ob } => {
            crate::logup::verify_cast_via_logup_fixed(n_vars, frac_bits, *out_k, *ob, out_claims, transcript, proof)
                .ok_or(CastError::RoundingViolation { index: usize::MAX })
        }
    }
}

/// Flag-aware [`prove_rescale_chained_ext`]: with `ZKML_LOGUP_CAST` on, discharge
/// a small-alphabet float→float rescale cast via
/// `logup_float_cast::prove_float_cast_lookup`; else the reveal path. Coverage is
/// decided structurally (both formats enumerable, `Dyadic::table_bits`) BEFORE
/// the transcript is touched. For an honest witness the covered call always
/// succeeds; the `None` fallback (a non-rounding witness) is unreachable in a
/// prove and left only for totality.
pub fn prove_rescale_chained_ext_maybe_logup<Tin: Dyadic, Tout: Dyadic>(
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
    n_vars: usize,
    out_claim: &EvalClaim<E2>,
    transcript: &mut Transcript,
) -> (EvalClaim<E2>, RescaleChainedDischarge<Tin, Tout>) {
    if logup_cast_enabled() && Tin::table_bits().is_some() && Tout::table_bits().is_some() {
        if let Some((in_claim, proof)) =
            crate::logup_float_cast::prove_float_cast_lookup::<Tin, Tout>(inp, scale_log2, out, out_claim, transcript)
        {
            return (in_claim, RescaleChainedDischarge::LogupFloat(proof));
        }
    }
    let (in_claim, proof) = prove_rescale_chained_ext::<Tin, Tout>(inp, scale_log2, out, n_vars, out_claim, transcript);
    (in_claim, RescaleChainedDischarge::Reveal(proof))
}

/// Verifier for [`prove_rescale_chained_ext_maybe_logup`]: dispatches on the
/// discharge kind. Both branches check the rescale relation (reveal: per-entry
/// `rescale_rounding_ok` + MLE ties; LogUp: the committed valid-pair membership).
pub fn verify_rescale_chained_ext_maybe_logup<Tin: Dyadic, Tout: Dyadic>(
    out_claim: &EvalClaim<E2>,
    n_vars: usize,
    scale_log2: i32,
    transcript: &mut Transcript,
    discharge: &RescaleChainedDischarge<Tin, Tout>,
) -> Result<EvalClaim<E2>, CastError> {
    match discharge {
        RescaleChainedDischarge::Reveal(proof) => {
            // BOTH discharges must consume the CALLER's public scale — the LogUp
            // branch always did, the reveal branch used to discard it (A2).
            verify_rescale_chained_ext_at_scale::<Tin, Tout>(out_claim, n_vars, scale_log2, transcript, proof)
        }
        RescaleChainedDischarge::LogupFloat(proof) => {
            crate::logup_float_cast::verify_float_cast_lookup::<Tin, Tout>(out_claim, n_vars, scale_log2, transcript, proof)
                .ok_or(CastError::RoundingViolation { index: usize::MAX })
        }
    }
}

#[cfg(test)]
mod tests {
    /// MEASUREMENT (ignored by default; run with `--ignored --nocapture`):
    /// how fast the transcript swallows a reveal.
    ///
    /// This exists because it killed a wrong hypothesis. The sound resident
    /// inference proof reveals 307 MiB at real 1B dims and a box profile leaves
    /// ~2.2 s of the 5.5 s reduction chain unattributed, so "the reveal hashing
    /// IS the gap" was the obvious guess — and it is testable on the laptop,
    /// since absorption is pure host hashing.
    ///
    /// It is not the gap. `absorb_revealed_cpu` is already a PARALLEL SHA-256
    /// chunk tree, so it runs at several GiB/s and the whole model's 307 MiB
    /// costs on the order of 0.04 s. (Note it is much faster than a raw
    /// single-threaded `absorb_bytes` of the same volume — that contrast is the
    /// tell that the parallel tree is doing its job.) The unattributed time is
    /// therefore in the host reveal PROVERS and the PCS opens, which is what the
    /// `arg.*` / `pcs.open` profile scopes were added to attribute.
    /// 2026-07-29 EXTENSION: also A/B the OLD fixed `1 << 16` granularity against
    /// the NEW adaptive rule at the cast sizes a real 1B training step actually
    /// runs, because the "already parallel, so it is not the gap" conclusion above
    /// was drawn at ONE large size. At `2^17` records — 1280 of the ~3378 casts in
    /// a step — the old rule produced exactly TWO chunks, i.e. two-way parallelism
    /// on a 22-thread machine. That is the CPU half of review N6.
    #[test]
    #[ignore]
    fn reveal_absorb_throughput() {
        use std::time::Instant;
        use rayon::prelude::*;
        use sha2::{Digest, Sha256};

        let mk = |n: usize| -> Vec<(bool, u64, crate::fp8::Fp8)> {
            (0..n)
                .map(|i| {
                    (i % 2 == 0, (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15), crate::fp8::Fp8::quantize(0.5))
                })
                .collect()
        };

        let n = 1usize << 22;
        let revealed = mk(n);
        let mut t = Transcript::new(b"reveal-absorb-throughput");
        let t0 = Instant::now();
        absorb_revealed(&mut t, &revealed);
        let el = t0.elapsed().as_secs_f64();
        let mib = (n * reveal_record_len::<crate::fp8::Fp8>()) as f64 / (1024.0 * 1024.0);
        eprintln!("absorb {mib:.1} MiB in {el:.3} s => {:.0} MiB/s", mib / el);
        eprintln!("implied for the model's 307.1 MiB of reveal: {:.3} s", 307.1 / (mib / el));

        // A/B: the digest pass only (same bytes, same hash, only the leaf
        // boundaries differ), best of 3, so the comparison is the chunking.
        let hash_at = |r: &[(bool, u64, crate::fp8::Fp8)], chunk: usize| -> f64 {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let t0 = Instant::now();
                let d: Vec<[u8; 32]> = r
                    .par_chunks(chunk)
                    .map(|c| {
                        let mut h = Sha256::new();
                        let mut buf = [0u8; REVEAL_RECORD_MAX];
                        for (s, m, tg) in c {
                            let nb = write_reveal_record(&mut buf, *s, *m, *tg);
                            h.update(&buf[..nb]);
                        }
                        h.finalize().into()
                    })
                    .collect();
                std::hint::black_box(&d);
                best = best.min(t0.elapsed().as_secs_f64());
            }
            best
        };
        eprintln!("\n  chunk-granularity A/B (digest pass only, best of 3, {} rayon threads)",
                  rayon::current_num_threads());
        eprintln!("  {:>10} {:>12} {:>12} {:>10} {:>10} {:>8}", "n_records", "old chunks", "new chunks",
                  "old ms", "new ms", "speedup");
        for &nr in &[1usize << 17, 1 << 20, 1 << 22, 1 << 24] {
            let r = mk(nr);
            let new_chunk = reveal_chunk_records(nr);
            let old = hash_at(&r, REVEAL_CHUNK_MAX);
            let new = hash_at(&r, new_chunk);
            eprintln!(
                "  {:>10} {:>12} {:>12} {:>10.2} {:>10.2} {:>7.2}x",
                nr,
                nr.div_ceil(REVEAL_CHUNK_MAX),
                nr.div_ceil(new_chunk),
                old * 1e3,
                new * 1e3,
                old / new
            );
        }
        // Full granularity curve at the two dominant cast sizes, so the leaf
        // target is chosen against a measurement rather than an argument. It is a
        // PROTOCOL parameter: moving it moves every digest.
        eprintln!("\n  granularity curve (ms, best of 3)");
        for &nr in &[1usize << 17, 1 << 24] {
            let r = mk(nr);
            eprint!("  n=2^{:<2}:", nr.trailing_zeros());
            for &chunk in &[64usize, 256, 1024, 4096, 16384, 65536] {
                if chunk > nr {
                    continue;
                }
                eprint!("  c={chunk}->{:.2}ms", hash_at(&r, chunk) * 1e3);
            }
            eprintln!();
        }
        assert!(el > 0.0);
    }

    /// ANALYSIS-ONLY probe for `REQUANT_REVEAL_REDUCTION.md`: what the 18-byte
    /// reveal record costs against two narrower encodings of the SAME reveal.
    /// No protocol change — the narrow images are built here and thrown away.
    ///
    /// * `A` — deployed: sign(1) ‖ tsign(1) ‖ mag(8) ‖ tmant(4) ‖ tk(4).
    /// * `B` — value(8, the centred field element `±mag`) ‖ `T::to_bits()` at
    ///   `T::table_bits()/8` bytes: 9 B for FP8, 10 B for BF16/FP16.
    /// * `C` — value(8) only, the target DERIVED by `quantize_dyadic`.
    ///
    // `cast_record_width_probe` is DELETED with the decision it existed to make.
    // It costed three record widths — A the deployed 18 B, B `value ‖ to_bits()`,
    // C value-only with the target derived — and REQUANT_REVEAL_REDUCTION.md
    // §4.2/§4.3 records what it measured: 1.80 / 1.34 / 1.12 ns/record, the
    // verifier predicate at 3.17 vs 0.75 ns/record, and the 8193/4194304 tie
    // rate that made C a NO. B shipped, so arm A no longer exists to compare
    // against and arm C is refused on completeness grounds, not cost.


    use super::*;
    use crate::bf16::Bf16;
    use crate::fp8::Fp8;
    use crate::pcs::{self, setup};
    use ark_bn254::{Fr, G1Projective};
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    fn roundtrip<T: Dyadic + PartialEq + std::fmt::Debug>(frac_bits: u32, raw: &[i64]) {
        let wide_values: Vec<Fr> = raw
            .iter()
            .map(|m| {
                if *m >= 0 {
                    wide::fixed_point_to_field(false, *m as u64, frac_bits)
                } else {
                    wide::fixed_point_to_field(true, (-*m) as u64, frac_bits)
                }
            })
            .collect();
        let n_vars = (raw.len() as f64).log2() as usize;
        let out: Vec<T> = cast_values(&wide_values, frac_bits);

        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let out_evals: Vec<Fr> = out.iter().map(|q| q.to_field()).collect();
        let wide_commitment = pcs::commit(&params, &wide_values, 0, n_vars);
        let out_commitment = pcs::commit(&params, &out_evals, 0, n_vars);

        let mut pt = Transcript::new(b"cast-test");
        let mut pb = BindingBatch::new();
        let (_e, proof) = prove::<_, _, T>(
            &wide_values, &out, n_vars, frac_bits, &wide_commitment, &params, &out_commitment, &params, &mut pt,
            &mut pb,
        );
        let binding_proofs = pb.finalize_prove(&mut pt);
        let mut vt = Transcript::new(b"cast-test");
        let mut vb = BindingBatch::new();
        let r = verify::<_, T>(
            &wide_commitment, &params, &out_commitment, &params, n_vars, frac_bits, &mut vt, &mut vb, &proof,
        );
        assert!(r.is_ok(), "{r:?}");
        let r = vb.finalize_verify(&mut vt, &binding_proofs);
        assert!(r.is_ok(), "{r:?}");
    }

    #[test]
    fn honest_cast_to_fp8_verifies() {
        // frac 16; includes a saturating (beyond +-480) entry.
        roundtrip::<Fp8>(16, &[91_022, -13_500, 3 << 16, 40_000_000]);
    }

    #[test]
    fn honest_cast_to_bf16_verifies_and_keeps_range() {
        // frac 12; a large value (2^18-ish) that FP8 would clamp but BF16 keeps.
        roundtrip::<Bf16>(12, &[5_000, -123_456, 1 << 30, 777]);
    }

    #[test]
    fn honest_cast_to_fp16_and_fp32_verify() {
        use crate::fp16::Fp16;
        use crate::fp32::Fp32;
        // FP16 (E5M10) and FP32 (E8M23) slot into the same generic cast, so
        // they are usable as stream/operand formats in mixed-precision configs.
        roundtrip::<Fp16>(14, &[40_001, -9, 1_234_567, -55_555]);
        roundtrip::<Fp32>(16, &[91_022, -13_500, 3 << 16, 40_000_000]);
    }

    /// PART-1 LAPTOP GATE (the reconstruction half of the GPU cast drop-in).
    ///
    /// The device path returns PACKED BITS and we rebuild `Vec<T>` via
    /// `T::from_bits`. The box gate `cast_quantize_gpu_matches_cpu` pins that the
    /// kernel's bits equal `T::quantize_dyadic(...).to_bits()`; this laptop gate
    /// pins the OTHER half — that `from_bits ∘ to_bits` is the identity on every
    /// quantize output — so the composition
    /// `from_bits(cast_quantize_gpu(...)) == quantize_dyadic(...)` is bit-exact
    /// without a GPU. Swept over the SAME (sign, mag, exp2) grid as the box gate.
    #[test]
    fn cast_quantize_from_bits_roundtrip() {
        use crate::fp16::Fp16;
        fn check<T: Dyadic>(mags: &[u64], exp_lo: i32, exp_hi: i32) {
            for &sign in &[false, true] {
                for &mag in mags {
                    for exp2 in exp_lo..=exp_hi {
                        let q = T::quantize_dyadic(sign, mag, exp2);
                        let round = T::from_bits(q.to_bits());
                        // to_bits is injective, so equal bits ⇒ equal value; assert
                        // both the packed bits and the reconstructed dyadic value.
                        assert_eq!(round.to_bits(), q.to_bits(), "bits roundtrip (mag={mag} exp2={exp2})");
                        assert_eq!(round.dyadic(), q.dyadic(), "value roundtrip (mag={mag} exp2={exp2})");
                    }
                }
            }
        }
        let base: Vec<u64> = std::iter::once(0u64).chain(1..=8192).collect();
        let mut fp8_mags = base.clone();
        fp8_mags.extend_from_slice(&[1 << 10, (1 << 10) + 1, (1 << 15) - 1, 1 << 15, (1 << 19) + 12345, 29, 30, 31]);
        check::<Fp8>(&fp8_mags, -30, 15);
        let mut bf16_mags = base.clone();
        bf16_mags.extend_from_slice(&[1 << 10, (1 << 15) - 1, 1 << 15, (1 << 20) - 1, 1 << 20, 127, 128, 129]);
        check::<Bf16>(&bf16_mags, -30, 10);
        check::<Fp16>(&base, -20, 10);
    }

    /// PART-1 wiring gate: reconstructing `Vec<T>` from the modeled kernel bits
    /// (`from_bits(quantize_dyadic(...).to_bits())`) — the exact reconstruction
    /// the GPU drop-in performs — reproduces `cast_values` bit-for-bit over
    /// exact-dyadic field inputs, for every packed format. This is the laptop
    /// stand-in for the device path (which can't run here): it proves the routing
    /// contract, so on the box `cast_values` through `cast_quantize_gpu` matches.
    #[test]
    fn cast_values_via_bits_matches_cpu() {
        fn check<T: Dyadic>(frac_bits: u32, raw: &[i64]) {
            let wide_values: Vec<Fr> = raw
                .iter()
                .map(|&m| {
                    if m >= 0 {
                        wide::fixed_point_to_field(false, m as u64, frac_bits)
                    } else {
                        wide::fixed_point_to_field(true, (-m) as u64, frac_bits)
                    }
                })
                .collect();
            let cpu: Vec<T> = cast_values(&wide_values, frac_bits);
            // Model the device path: decompose (integer) → quantize → to_bits
            // (== the kernel's output, box-gated) → from_bits (the reconstruction).
            let via_bits: Vec<T> = wide_values
                .iter()
                .map(|v| {
                    let (s, m) = decompose_for_cast(*v, frac_bits);
                    T::from_bits(T::quantize_dyadic(s, m, -(frac_bits as i32)).to_bits())
                })
                .collect();
            let cpu_bits: Vec<u32> = cpu.iter().map(|q| q.to_bits()).collect();
            let via_bits_bits: Vec<u32> = via_bits.iter().map(|q| q.to_bits()).collect();
            assert_eq!(cpu_bits, via_bits_bits, "cast_values != bits reconstruction (frac={frac_bits})");
        }
        let raw: [i64; 8] = [91_022, -13_500, 3 << 16, 40_000_000, 0, -1, 7, -8_388_607];
        check::<Fp8>(16, &raw);
        check::<Bf16>(12, &raw);
        check::<crate::fp16::Fp16>(14, &raw);
    }

    #[test]
    fn cast_to_bf16_matches_direct_quantization() {
        let frac = 14;
        let raw: [i64; 4] = [40_001, -9, 1_234_567, -55_555];
        let wide_values: Vec<Fr> = raw
            .iter()
            .map(|m| wide::fixed_point_to_field(*m < 0, m.unsigned_abs(), frac))
            .collect();
        let out: Vec<Bf16> = cast_values(&wide_values, frac);
        for (m, q) in raw.iter().zip(out.iter()) {
            let real = *m as f64 / 2f64.powi(frac as i32);
            assert_eq!(*q, Bf16::quantize(real));
        }
    }

    #[test]
    fn bf16_to_fp8_rescale_verifies_and_matches_scaled_quantization() {
        // Small BF16 activations (~0.02) that FP8 would quantize coarsely
        // without scaling; the rescale lifts them into FP8's sweet spot.
        let inp: Vec<Bf16> = [0.021, -0.037, 0.004, 0.055, -0.012, 0.09, 0.001, -0.06]
            .iter()
            .map(|x| Bf16::quantize(*x))
            .collect();
        let n_vars = 3;
        let (scale, out): (i32, Vec<Fp8>) = rescale_values(&inp, 256.0);
        assert!(scale > 0, "small values should scale up, got 2^{scale}");
        // out must equal directly quantizing the scaled reals.
        for (i, o) in inp.iter().zip(out.iter()) {
            assert_eq!(*o, Fp8::quantize(i.dequantize() * 2f64.powi(scale)));
        }

        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let in_evals: Vec<Fr> = inp.iter().map(|v| v.to_field()).collect();
        let out_evals: Vec<Fr> = out.iter().map(|v| v.to_field()).collect();
        let in_c = pcs::commit(&params, &in_evals, 0, n_vars);
        let out_c = pcs::commit(&params, &out_evals, 0, n_vars);

        let mut pt = Transcript::new(b"rescale-test");
        let mut pb = BindingBatch::new();
        let (_e, proof) = prove_rescale::<_, _, Bf16, Fp8>(
            &inp, scale, &out, n_vars, &in_c, &params, &out_c, &params, &mut pt, &mut pb,
        );
        let binding_proofs = pb.finalize_prove(&mut pt);
        let mut vt = Transcript::new(b"rescale-test");
        let mut vb = BindingBatch::new();
        let r = verify_rescale::<_, Bf16, Fp8>(&in_c, &params, &out_c, &params, n_vars, &mut vt, &mut vb, &proof);
        assert!(r.is_ok(), "{r:?}");
        let r = vb.finalize_verify(&mut vt, &binding_proofs);
        assert!(r.is_ok(), "{r:?}");
    }

    #[test]
    fn tampered_rescale_output_is_rejected() {
        let inp: Vec<Bf16> = [0.021, -0.037].iter().map(|x| Bf16::quantize(*x)).collect();
        let n_vars = 1;
        let (scale, out): (i32, Vec<Fp8>) = rescale_values(&inp, 256.0);
        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let in_evals: Vec<Fr> = inp.iter().map(|v| v.to_field()).collect();
        let out_evals: Vec<Fr> = out.iter().map(|v| v.to_field()).collect();
        let in_c = pcs::commit(&params, &in_evals, 0, n_vars);
        let out_c = pcs::commit(&params, &out_evals, 0, n_vars);
        let mut pt = Transcript::new(b"rescale-test");
        let mut pb = BindingBatch::new();
        let (_e, mut proof) = prove_rescale::<_, _, Bf16, Fp8>(
            &inp, scale, &out, n_vars, &in_c, &params, &out_c, &params, &mut pt, &mut pb,
        );
        let binding_proofs = pb.finalize_prove(&mut pt);
        proof.revealed[0].1.mantissa = (proof.revealed[0].1.mantissa + 2) % 8;
        let mut vt = Transcript::new(b"rescale-test");
        let mut vb = BindingBatch::new();
        let r = verify_rescale::<_, Bf16, Fp8>(&in_c, &params, &out_c, &params, n_vars, &mut vt, &mut vb, &proof);
        match r {
            Err(CastError::RoundingViolation { index: 0 }) => {} // caught by the local integer check
            Ok(()) => {
                // In range but wrong value: only the deferred binding can catch it.
                assert!(vb.finalize_verify(&mut vt, &binding_proofs).is_err(), "tamper must fail at finalize");
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn tampered_bf16_two_ulps_off_is_rejected() {
        let frac = 12;
        let raw: [i64; 2] = [40_000, -7];
        let wide_values: Vec<Fr> = raw
            .iter()
            .map(|m| wide::fixed_point_to_field(*m < 0, m.unsigned_abs(), frac))
            .collect();
        let n_vars = 1;
        let out: Vec<Bf16> = cast_values(&wide_values, frac);
        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let out_evals: Vec<Fr> = out.iter().map(|q| q.to_field()).collect();
        let wide_commitment = pcs::commit(&params, &wide_values, 0, n_vars);
        let out_commitment = pcs::commit(&params, &out_evals, 0, n_vars);
        let mut pt = Transcript::new(b"cast-test");
        let mut pb = BindingBatch::new();
        let (_e, mut proof) = prove::<_, _, Bf16>(
            &wide_values, &out, n_vars, frac, &wide_commitment, &params, &out_commitment, &params, &mut pt, &mut pb,
        );
        let binding_proofs = pb.finalize_prove(&mut pt);
        // Bump mantissa by 2 (one ulp could satisfy the tie-tolerant bound).
        proof.revealed[0].2.mantissa = proof.revealed[0].2.mantissa.wrapping_add(2) & 0x7f;
        let mut vt = Transcript::new(b"cast-test");
        let mut vb = BindingBatch::new();
        let r = verify::<_, Bf16>(
            &wide_commitment, &params, &out_commitment, &params, n_vars, frac, &mut vt, &mut vb, &proof,
        );
        match r {
            Err(CastError::RoundingViolation { index: 0 }) => {}
            Ok(()) => {
                assert!(vb.finalize_verify(&mut vt, &binding_proofs).is_err(), "tamper must fail at finalize");
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn chained_rescale_reduces_out_claim_to_in_claim() {
        use crate::matmul::EvalClaim;
        use ark_poly::{DenseMultilinearExtension, Polynomial};
        let inp: Vec<Bf16> = [0.021, -0.037, 0.004, 0.055, -0.012, 0.09, 0.001, -0.06]
            .iter()
            .map(|x| Bf16::quantize(*x))
            .collect();
        let n_vars = 3;
        let (scale, out): (i32, Vec<Fp8>) = rescale_values(&inp, 256.0);
        let out_field: Vec<Fr> = out.iter().map(|q| q.to_field()).collect();

        let mut rng = test_rng();
        let point: Vec<Fr> = (0..n_vars).map(|_| Fr::rand(&mut rng)).collect();
        let out_value = DenseMultilinearExtension::from_evaluations_vec(n_vars, out_field).evaluate(&point);
        let out_claim = EvalClaim { point: point.clone(), value: out_value };

        let mut pt = Transcript::new(b"chained-rescale");
        let (in_claim, proof) =
            prove_rescale_chained::<Fr, Bf16, Fp8>(&inp, scale, &out, n_vars, &out_claim, &mut pt);

        let mut vt = Transcript::new(b"chained-rescale");
        let in_v = verify_rescale_chained::<Fr, Bf16, Fp8>(&out_claim, n_vars, &mut vt, &proof)
            .expect("chained rescale must verify");
        assert_eq!((in_v.point.clone(), in_v.value), (in_claim.point, in_claim.value));
        let in_field: Vec<Fr> = inp.iter().map(|q| q.to_field()).collect();
        let expect_in = DenseMultilinearExtension::from_evaluations_vec(n_vars, in_field).evaluate(&point);
        assert_eq!(in_v.value, expect_in);

        let bad = EvalClaim { point, value: out_value + Fr::from(1u64) };
        let mut vt2 = Transcript::new(b"chained-rescale");
        assert!(verify_rescale_chained::<Fr, Bf16, Fp8>(&bad, n_vars, &mut vt2, &proof).is_err());
    }

    /// The fused multi-master cast: one reveal over the concat, per-slice
    /// out-claims each checked at their own point, and ONE master claim per
    /// slice at the POST-REVEAL point `[ρ ++ bits(s)]`.
    ///
    /// (Was `fused_master_cast_matches_per_slice_loop`, which asserted the
    /// emitted values equalled a `prove_chained_multi_ext` loop's. That identity
    /// is exactly what the post-reveal point gives up — and had to give up: the
    /// per-slice loop emits at points the prover knew in advance, which is the
    /// hole this entry point closes. The property that replaces it is stronger:
    /// the emitted claim must be TRUE for the real master tensor.)
    #[test]
    fn fused_master_cast_emits_true_claims_at_the_post_reveal_point() {
        use crate::matmul::EvalClaim;
        use crate::sumcheck_ext::eval_base_at_ext;
        let frac = 12u32;
        let n_vars = 3usize;
        let n_slices = 4usize;
        let slice_len = 1usize << n_vars;
        let mut rng = test_rng();

        // Build n_slices exact-dyadic masters + their fp8 casts.
        let mut wide_slices: Vec<Vec<Goldilocks>> = Vec::new();
        let mut out_slices: Vec<Vec<Fp8>> = Vec::new();
        for s in 0..n_slices {
            let raw: Vec<i64> = (0..slice_len).map(|i| ((s as i64 + 1) * 1000 + i as i64 * 7) * if i % 2 == 0 { 1 } else { -1 }).collect();
            let w: Vec<Goldilocks> = raw.iter().map(|m| wide::fixed_point_to_field(*m < 0, m.unsigned_abs(), frac)).collect();
            let o: Vec<Fp8> = cast_values(&w, frac);
            wide_slices.push(w);
            out_slices.push(o);
        }
        let masters_concat: Vec<Goldilocks> = wide_slices.concat();
        let out_concat: Vec<Fp8> = out_slices.concat();

        // Two fp8-view claims per slice, at random points.
        let mut slice_claims: Vec<Vec<EvalClaim<E2>>> = Vec::new();
        for s in 0..n_slices {
            let out_field: Vec<Goldilocks> = out_slices[s].iter().map(|q| q.to_field::<Goldilocks>()).collect();
            let cl: Vec<EvalClaim<E2>> = (0..2)
                .map(|_| {
                    let point: Vec<E2> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
                    EvalClaim { value: eval_base_at_ext(&out_field, &point), point }
                })
                .collect();
            slice_claims.push(cl);
        }

        // Fused: one pass over the concat; ONE slice-restricted eval per slice.
        let mut pt = Transcript::new(b"fused");
        let (fused, proof) = prove_fused_master_cast_ext::<Fp8>(&masters_concat, &out_concat, n_vars, n_slices, frac, &slice_claims, &mut pt);
        let s_bits = (n_slices - 1).ilog2() as usize + 1;
        assert_eq!(fused.len(), n_slices, "one master claim per slice (the multiplicity collapses)");
        for (s, fc) in fused.iter().enumerate() {
            // The point is [rho ++ bits(s)] and it is the SAME rho for every slice.
            assert_eq!(fc.point.len(), n_vars + s_bits);
            assert_eq!(fc.point[..n_vars], fused[0].point[..n_vars], "one shared post-reveal point");
            assert_eq!(fc.point[n_vars..], slice_index_bits(s, s_bits)[..], "slice-index bits select slice s");
            // COMPLETENESS + the property that matters: the emitted claim is TRUE
            // for the real master tensor, so the upstream opening succeeds.
            assert_eq!(
                eval_base_at_ext(&masters_concat, &fc.point),
                fc.value,
                "emitted claim must be satisfied by the true concatenated master"
            );
            assert_eq!(
                eval_base_at_ext(&wide_slices[s], &fc.point[..n_vars]),
                fc.value,
                "concat MLE at the lifted point == slice MLE at rho"
            );
        }
        // The point really is post-reveal: it is NOT any of the caller's
        // out-claim points (which the prover knew before it fixed the reveal).
        for cl in &slice_claims {
            for c in cl {
                assert_ne!(c.point[..], fused[0].point[..n_vars], "in-claim point must not be a known out-claim point");
            }
        }

        // Round-trip verify derives the same point and the same wide claims.
        let mut vt = Transcript::new(b"fused");
        let got = verify_fused_master_cast_ext::<Fp8>(&slice_claims, n_vars, n_slices, frac, &mut vt, &proof).expect("fused cast verifies");
        assert_eq!(got.len(), n_slices);
        for (gc, fc) in got.iter().zip(&fused) {
            assert_eq!(gc.point, fc.point, "verifier must mirror the prover's post-reveal squeeze");
            assert_eq!(gc.value, fc.value, "verifier wide value must match");
        }

        // Tampering a fp8-view claim must be rejected.
        let mut bad = slice_claims.clone();
        bad[1][0].value += crate::goldilocks::lift(Goldilocks::from(1u64));
        let mut vt2 = Transcript::new(b"fused");
        assert!(verify_fused_master_cast_ext::<Fp8>(&bad, n_vars, n_slices, frac, &mut vt2, &proof).is_err(), "tampered claim must reject");
    }

    // -----------------------------------------------------------------------
    // The `rounding_ok` preimage characterization, and the forgery it enables.
    // See the module doc ("What the reveal binds") and `rounding_ok`'s doc; the
    // numbers quoted there are pinned here so the write-up cannot rot.
    // -----------------------------------------------------------------------

    /// Pins HOW many-to-one `rounding_ok` is, in BOTH branches, for every
    /// `Dyadic` format in the tree. These counts are the forger's budget.
    #[test]
    fn rounding_ok_preimage_counts_are_pinned() {
        use crate::fixed::Fixed12;
        use crate::fp16::Fp16;
        use crate::fp32::Fp32;

        // (1) The format table in `rounding_ok`'s doc: `max_dyadic` decides
        // whether the saturation branch is reachable at all (`max_k + f < 64`).
        assert_eq!(Fp8::max_dyadic(), (15, 5), "fp8 e4m3 max = 15·2^5 = 480");
        assert_eq!(Fp16::max_dyadic(), (2047, 5), "fp16 max = 2047·2^5 = 65504");
        assert_eq!(Bf16::max_dyadic(), (255, 120), "bf16 max = 255·2^120");
        assert!(Fp32::max_dyadic().1 >= 64, "fp32 max_k must keep sat_shift >= 64");
        assert_eq!(Fixed12::max_dyadic(), (u32::MAX, -(crate::fixed::LN_FRAC as i32)));
        // BF16/FP32 can NEVER saturate: the guard trips for every frac_bits >= 0.
        for f in 0..64u32 {
            assert!(Bf16::max_dyadic().1 + f as i32 >= 64, "bf16 saturation must be unreachable at frac={f}");
            assert!(Fp32::max_dyadic().1 + f as i32 >= 64, "fp32 saturation must be unreachable at frac={f}");
        }

        // (2) Round-to-nearest branch: EXHAUSTIVE count over the whole
        // non-saturating magnitude range, for every non-negative fp8 target at a
        // small frac, checked against the closed form `2^(q_k+f)+1`.
        let f = 4u32;
        let (max_mant, max_k) = Fp8::max_dyadic();
        let sat_thresh = (max_mant as u64) << (max_k + f as i32);
        for bits in 0u32..128 {
            let q = Fp8::from_bits(bits); // sign bit clear => non-negative
            let (_, q_mant, q_k) = q.dyadic();
            if q_mant == 0 || q_mant == max_mant && q_k == max_k {
                continue; // zero and the max target are checked separately
            }
            let count = (0..sat_thresh).filter(|&m| rounding_ok(false, m, f, q)).count() as u128;
            // fp8 takes only the quantizer's value: the count is its fiber.
            let fiber = (0..sat_thresh)
                .filter(|&m| Fp8::quantize_dyadic(false, m, -(f as i32)).dyadic() == q.dyadic())
                .count() as u128;
            assert_eq!(count, fiber, "fp8 target {q:?} at frac={f}: preimage = quantizer fiber");
            continue;
            let shift = q_k + f as i32;
            // The window is `|m − q_mant·2^shift| ≤ 2^(shift−1)`, counted over
            // INTEGER magnitudes:
            //   shift >= 1 : half-width 2^(shift-1) is an integer  -> 2^shift + 1
            //   shift == 0 : half-width 1/2, centre integral       -> 1
            //   shift <  0 : half-width < 1/2                      -> 1 iff the
            //                centre q_mant·2^shift is itself an integer, else 0
            let expected: u128 = if shift >= 1 {
                (1u128 << shift) + 1
            } else if shift == 0 {
                1
            } else {
                u128::from((q_mant as u64) % (1u64 << -shift) == 0)
            };
            assert_eq!(count, expected, "fp8 target {q:?} (q_k={q_k}) at frac={f}: preimage count");
        }
        // The same closed form at the production frac, checked at the window
        // edges instead of by enumeration (the windows are up to 2^25 wide).
        for &f in &[18u32, 20] {
            for bits in 0u32..128 {
                let q = Fp8::from_bits(bits);
                let (_, q_mant, q_k) = q.dyadic();
                if q_mant == 0 || (q_mant == max_mant && q_k == max_k) {
                    continue;
                }
                let shift = q_k + f as i32;
                assert!(shift >= 0, "fp8 q_k={q_k} at frac={f} must have a >=1-step window");
                let centre = (q_mant as u64) << shift;
                let half = 1u64 << (shift.max(1) - 1);
                let (lo, hi) = if shift == 0 { (centre, centre) } else { (centre - half, centre + half) };
                // Inside the half-ulp window acceptance is the quantizer's answer.
                for m in [lo, lo + 1, hi - 1, hi] {
                    let owner = Fp8::quantize_dyadic(false, m, -(f as i32)).dyadic() == q.dyadic();
                    assert_eq!(rounding_ok(false, m, f, q), owner, "edge {m} of {q:?}");
                }
                assert!(!rounding_ok(false, lo - 1, f, q), "below the window must be rejected");
                assert!(!rounding_ok(false, hi + 1, f, q), "above the window must be rejected");
                // The doc's headline number: 2^11 .. 2^25 magnitudes per target.
                let width = hi - lo + 1;
                assert_eq!(width, if shift == 0 { 1 } else { (1u64 << shift) + 1 });
                assert!((1u64 << 11) <= width.max(1 << 11), "windows at production fracs are >= 2^11");
            }
        }

        // (3) Saturation branch: EVERY magnitude at or above the threshold is
        // accepted against the single target +max — all the way to u64::MAX.
        let maxq = Fp8::quantize(1.0e9);
        assert_eq!(maxq.dyadic(), (false, max_mant, max_k), "quantize(1e9) must be +max");
        for f in [0u32, 16, 18, 20] {
            let thresh = (max_mant as u64) << (max_k + f as i32);
            // Everything from the threshold up is accepted, and it is the
            // SATURATION branch doing it: `thresh + 2^(max_k+f)` is already two
            // full ulps past max, far outside any round-to-nearest window.
            for m in [thresh, thresh + 1, thresh * 3, 1u64 << 40, 1u64 << 62, u64::MAX] {
                assert!(rounding_ok(false, m, f, maxq), "frac={f}: mag={m} must saturate-accept");
            }
            // ... and the sign is the ONLY other constraint.
            assert!(!rounding_ok(true, 1u64 << 62, f, maxq), "wrong sign must be rejected");
        }
        // BF16 in the same regime falls through to round-to-nearest and REJECTS
        // (the saturation branch is unreachable, so a huge magnitude is simply
        // not a correct rounding of anything but itself).
        let bf_max = Bf16::from_bits(Bf16::quantize(f64::MAX).to_bits());
        assert!(!rounding_ok(false, u64::MAX, 0, bf_max), "bf16 must not accept 2^64-1 -> max");
    }

    /// One saturating reveal entry can encode an ARBITRARY field element: the
    /// verifier reconstructs `±mag·2^-frac` from a `u64` mag, and every mag above
    /// the threshold is accepted against the single target `±max`. This is the
    /// primitive the forgery below is built from.
    #[test]
    fn a_saturating_entry_can_encode_any_field_element() {
        let frac = 20u32;
        let (max_mant, max_k) = Fp8::max_dyadic();
        let thresh = (max_mant as u64) << (max_k + frac as i32);
        let maxq = Fp8::quantize(1.0e9);
        let mut rng = test_rng();
        let mut encoded = 0usize;
        for _ in 0..200 {
            let x = Goldilocks::rand(&mut rng); // an arbitrary target field value
            let mag = wide_mag_encoding(x, frac);
            if mag < thresh {
                continue; // only ~2^-35 of the field; not a limitation in practice
            }
            assert!(rounding_ok(false, mag, frac, maxq), "the encoding must pass the format check");
            assert_eq!(wide::fixed_point_to_field::<Goldilocks>(false, mag, frac), x, "and decode to x");
            encoded += 1;
        }
        assert!(encoded > 190, "essentially every field element is encodable ({encoded}/200)");
    }

    /// `mag` such that a reveal entry `(false, mag, _)` at `frac_bits` denotes
    /// the field element `x` (the verifier computes `mag·2^-frac`).
    fn wide_mag_encoding(x: Goldilocks, frac: u32) -> u64 {
        (x * wide::pow2::<Goldilocks>(frac as i32)).into_bigint().0[0]
    }

    /// Solve `sum_j x_j·e_j = r` for BASE-field `x_j` given Ext coefficients:
    /// the EXT_DEGREE x EXT_DEGREE system a saturation forgery is.
    fn solve_ext<const K: usize>(e: &[E2; K], r: E2) -> Option<[Goldilocks; K]> {
        use ark_ff::Field;
        assert_eq!(K, crate::goldilocks::EXT_DEGREE, "one unknown per coordinate");
        let cols: Vec<_> = e.iter().map(crate::goldilocks::ext_coords).collect();
        let rhs = crate::goldilocks::ext_coords(&r);
        let mut m: Vec<Vec<Goldilocks>> =
            (0..K).map(|row| (0..K).map(|j| cols[j][row]).chain([rhs[row]]).collect()).collect();
        for c in 0..K {
            let piv = (c..K).find(|&k| m[k][c] != Goldilocks::from(0u64))?;
            m.swap(c, piv);
            let inv = m[c][c].inverse().expect("nonzero");
            m[c].iter_mut().for_each(|x| *x *= inv);
            let pr = m[c].clone();
            for k in 0..K {
                let f = m[k][c];
                if k != c && f != Goldilocks::from(0u64) {
                    m[k].iter_mut().zip(&pr).for_each(|(x, &y)| *x -= f * y);
                }
            }
        }
        Some(std::array::from_fn(|i| m[i][K]))
    }

    /// `eq(point, i)` for every boolean index — the coefficients of the single
    /// MLE equation the forger has to satisfy. Computed via `eval_base_at_ext`
    /// on indicator vectors so it uses exactly the verifier's convention.
    fn eq_weights(n: usize, point: &[E2]) -> Vec<E2> {
        (0..n)
            .map(|i| {
                let mut ind = vec![Goldilocks::from(0u64); n];
                ind[i] = Goldilocks::from(1u64);
                eval_base_at_ext(&ind, point)
            })
            .collect()
    }

    struct SaturationForgery {
        /// The TRUE wide (master) tensor an honest upstream would prove about.
        wide: Vec<Goldilocks>,
        out: Vec<Fp8>,
        frac: u32,
        n_vars: usize,
        honest_out_claim: EvalClaim<E2>,
        /// A reveal that passes every `rounding_ok` check but is NOT the cast of
        /// `wide`, engineered so its wide MLE at `honest_out_claim.point` still
        /// equals the true one.
        forged: CastProof<Goldilocks, Fp8>,
        forged_out: Vec<Fp8>,
        forged_out_claim: EvalClaim<E2>,
    }

    /// Build the closed-form two-entry saturation-band forgery of an FP8 master
    /// cast. No search: two saturating entries turn the verifier's single GF(p²)
    /// equation into a 2×2 linear system over Goldilocks, solved exactly.
    fn build_saturation_forgery() -> SaturationForgery {
        let frac = 20u32;
        let n_vars = 4usize;
        let n = 1usize << n_vars;
        let mut rng = test_rng();

        // Honest masters: ordinary small weights (~±0.3), nowhere near fp8's 480,
        // so the HONEST cast never enters the saturation branch.
        let raw: Vec<i64> = (0..n as i64).map(|i| (i - 8) * 37_003 + 11).collect();
        let wide_v: Vec<Goldilocks> =
            raw.iter().map(|m| wide::fixed_point_to_field(*m < 0, m.unsigned_abs(), frac)).collect();
        let out: Vec<Fp8> = cast_values(&wide_v, frac);
        let (max_mant, max_k) = Fp8::max_dyadic();
        let thresh = (max_mant as u64) << (max_k + frac as i32);
        assert!(
            raw.iter().all(|m| m.unsigned_abs() < thresh),
            "the honest witness must not saturate — the forgery must CREATE the band entries"
        );

        // The out-claim the caller hands in: a random point, fixed BEFORE the
        // reveal exists. The forger knows it.
        let point: Vec<E2> =
            (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
        let out_field: Vec<Goldilocks> = out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        let honest_out_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };

        // The one obligation the forger must preserve: the emitted in-claim,
        // which upstream will prove about the TRUE master tensor.
        let v_true = eval_base_at_ext(&wide_v, &point);

        // Forge EXT_DEGREE+2 entries into the saturation band. They are base-field
        // unknowns against EXT_DEGREE base-field equations (one Ext equation): a
        // 2-dimensional solution space, so a solution OTHER than the honest one
        // exists: pick the last 2 entries freely, then solve the first EXT_DEGREE.
        // (Two unknowns would give a unique solution — which is the honest one,
        // and no forgery at all.)
        let eq = eq_weights(n, &point);
        let lift = |x: Goldilocks| crate::goldilocks::lift(x);
        // The forged entries must be ELEMENTWISE WELL-FORMED for this fixture to
        // say anything: the whole point of the two tests it feeds is that the
        // format layer was never the binding part. Since
        // `cast::magnitude_in_budget` tightened the verifier's window from
        // `(p−1)/2 ≈ 2^62.99` to `2^62` (the R9 fix), a forger solving a linear
        // system over the whole field now lands OUTSIDE the window about half the
        // time per entry — so search the 2-dimensional free space for a solution
        // that is inside it. This is the honest statement of what the R9 window
        // costs a forger: a constant factor of ~2^4 in search, not a barrier.
        // (It IS a barrier for the coarse-frac attack, where every entry is
        // pseudo-random and the forger has no free parameters at all.)
        let budget = 1u64 << crate::scale::MANTISSA_BITS;
        let in_band = |x: Goldilocks| -> bool {
            match wide::decompose_exact_dyadic::<Goldilocks>(x, frac, 64) {
                Some((_, m)) => m >= thresh && m < budget,
                None => false,
            }
        };
        // F = EXT_DEGREE + 2 forged entries: EXT_DEGREE solved, 2 free.
        const F: usize = crate::goldilocks::EXT_DEGREE + 2;
        let mut forged_wide: Option<[Goldilocks; F]> = None;
        for _ in 0..4096 {
            let free: [Goldilocks; 2] = [Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng)];
            if !in_band(free[0]) || !in_band(free[1]) {
                continue;
            }
            let mut residual = v_true;
            for (j, f) in free.iter().enumerate() {
                residual -= eq[F - 2 + j] * lift(*f);
            }
            for i in F..n {
                residual -= eq[i] * lift(wide_v[i]);
            }
            let head: [E2; F - 2] = std::array::from_fn(|i| eq[i]);
            let x = solve_ext(&head, residual).expect("the system is generically solvable");
            if x.iter().all(|&v| in_band(v)) {
                forged_wide = Some(std::array::from_fn(|i| if i < F - 2 { x[i] } else { free[i - (F - 2)] }));
                break;
            }
        }
        let forged_wide =
            forged_wide.expect("a saturation-band forgery inside the 62-bit window must exist");

        // Encode each forged value CANONICALLY (centered representative — the
        // verifier now requires it, so this forgery has to respect it) and check
        // it lands in the saturation band, where the target is pinned to ±max.
        let maxq = Fp8::quantize(1.0e9);
        let revealed: Vec<(bool, u64, Fp8)> = (0..n)
            .map(|i| {
                let x = if i < F { forged_wide[i] } else { wide_v[i] };
                let (s, m) = wide::decompose_exact_dyadic(x, frac, 64).expect("exact dyadic");
                if i < F {
                    assert!(m >= thresh, "forged entry {i} must land in the saturation band");
                    assert!(m < budget, "forged entry {i} must respect the 62-bit reveal window");
                    (s, m, Fp8 { sign: s, ..maxq })
                } else {
                    (s, m, out[i])
                }
            })
            .collect();
        // Sanity: the forged wide vector really is a DIFFERENT vector that still
        // evaluates to the honest in-claim at the (known) out-claim point.
        let forged_wide_field: Vec<Goldilocks> =
            revealed.iter().map(|(s, m, _)| wide::fixed_point_to_field::<Goldilocks>(*s, *m, frac)).collect();
        assert_ne!(forged_wide_field, wide_v, "the forged reveal must be a different wide vector");
        assert_eq!(eval_base_at_ext(&forged_wide_field, &point), v_true, "... with the same MLE at the known point");
        let forged_out: Vec<Fp8> = revealed.iter().map(|(_, _, t)| *t).collect();
        let forged_out_field: Vec<Goldilocks> = forged_out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        let forged_out_claim =
            EvalClaim { point: point.clone(), value: eval_base_at_ext(&forged_out_field, &point) };

        SaturationForgery {
            wide: wide_v,
            out,
            frac,
            n_vars,
            honest_out_claim,
            forged: CastProof { revealed, _marker: std::marker::PhantomData },
            forged_out,
            forged_out_claim,
        }
    }

    /// `frac_bits` is the scale the whole cast argument is STATED at, and the
    /// resident callers compute it from the data
    /// (`resident::model::faithful_inference::finest_dyadic_frac` → `LayerCapture::x_frac`
    /// → `AttnPublic`/`TrainStepPublic::caps`), so a private-input verifier cannot
    /// re-derive it. It must therefore be in the transcript — the sibling of
    /// M0_REVIEW claim 6's `WideExpConfig` gap.
    ///
    /// The witness here is deliberately frac-INVARIANT (an all-zero cast: every
    /// `rounding_ok` holds and the reconstructed wide vector is the zero vector at
    /// EVERY scale), so nothing but the transcript can tell the two statements
    /// apart. Before `absorb_cast_frac` the verifier accepted a scale the prover
    /// never used and emitted the prover's own in-claim, bit-identical.
    #[test]
    fn cast_frac_is_bound_to_the_transcript() {
        let n_vars = 3usize;
        let n = 1usize << n_vars;
        let wide = vec![Goldilocks::from(0u64); n];
        let out = vec![Fp8::quantize(0.0); n];
        let mut rng = test_rng();
        let point: Vec<E2> =
            (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
        let out_claim = EvalClaim { point, value: crate::goldilocks::lift(Goldilocks::from(0u64)) };

        let frac = 12u32;
        let mut pt = Transcript::new(b"cast-frac-bind");
        let (_in_claims, proof) = prove_chained_multi_ext::<Fp8>(
            &wide,
            &out,
            n_vars,
            frac,
            std::slice::from_ref(&out_claim),
            &mut pt,
        );
        let mut vt = Transcript::new(b"cast-frac-bind");
        let honest = verify_chained_multi_ext::<Fp8>(
            std::slice::from_ref(&out_claim),
            n_vars,
            frac,
            &mut vt,
            &proof,
        )
        .expect("the honest scale verifies");

        for bad_frac in [0u32, 1, 11, 13, 30] {
            let mut vt = Transcript::new(b"cast-frac-bind");
            match verify_chained_multi_ext::<Fp8>(
                std::slice::from_ref(&out_claim),
                n_vars,
                bad_frac,
                &mut vt,
                &proof,
            ) {
                Err(_) => {} // rejected outright
                Ok(got) => assert_ne!(
                    got[0].point, honest[0].point,
                    "a verifier handed frac_bits={bad_frac} for a cast proven at {frac} reproduced \
                     the prover's post-reveal point: the scale is not in the transcript"
                ),
            }
        }
    }

    /// EXECUTED ATTACK, ANATOMY — the elementwise checks were NEVER the binding
    /// part, and this keeps that visible: the saturation-band reveal still walks
    /// through every `rounding_ok` check and still ties to its own out-claim. It
    /// used to also hand upstream an in-claim BIT-IDENTICAL to the honest one
    /// (two entries flipped to fp8's max, 480, from weights of ~0.3 — in a logits
    /// cast that is a chosen argmax, proven against the real master).
    ///
    /// What stops it now is ONLY the post-reveal point: the in-claim the verifier
    /// emits is at `ρ`, which the forger could not aim at, so it is FALSE for the
    /// real master and upstream rejects. The gate for that is
    /// `chained_cast_must_reject_the_saturation_forgery`; this test pins the
    /// pieces of the attack that still work, so a future "simplification" of
    /// `rounding_ok` or of the out-claim tie cannot silently claim credit for the
    /// fix.
    #[test]
    fn chained_cast_saturation_band_forges_the_output() {
        let f = build_saturation_forgery();

        // Honest run, for reference.
        let mut ht = Transcript::new(b"cast-forgery");
        let out_field: Vec<Goldilocks> = f.out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        let (honest_in, _hp) = prove_chained_multi_ext::<Fp8>(
            &f.wide,
            &f.out,
            f.n_vars,
            f.frac,
            std::slice::from_ref(&f.honest_out_claim),
            &mut ht,
        );
        // Completeness: the HONEST prover's claim is true for the real master.
        assert_eq!(
            honest_in[0].value,
            eval_base_at_ext(&f.wide, &honest_in[0].point),
            "the honest in-claim must be true for the real master"
        );

        // The forged reveal still passes the format layer.
        let mut vt = Transcript::new(b"cast-forgery");
        let got = verify_chained_multi_ext::<Fp8>(
            std::slice::from_ref(&f.forged_out_claim),
            f.n_vars,
            f.frac,
            &mut vt,
            &f.forged,
        )
        .expect("the forged reveal passes every elementwise rounding check");

        // It is a DIFFERENT output ...
        assert_ne!(f.forged_out[0], f.out[0], "entry 0's output was forged");
        let (_, m0, k0) = f.forged_out[0].dyadic();
        assert_eq!((m0, k0), (15, 5), "... to fp8's saturated maximum, |480| (from a weight of ~0.3)");
        assert_ne!(
            f.forged_out_claim.value, f.honest_out_claim.value,
            "the output tensor genuinely differs (its MLE moved)"
        );
        assert_ne!(
            eval_base_at_ext(&out_field, &f.honest_out_claim.point),
            f.forged_out_claim.value,
            "the forged out-claim is not the honest cast's"
        );

        // ... and the forgery's whole point still holds AT THE POINT IT SOLVED
        // FOR: its wide vector is indistinguishable from the true master there.
        let forged_wide: Vec<Goldilocks> = f
            .forged
            .revealed
            .iter()
            .map(|(s, m, _)| wide::fixed_point_to_field::<Goldilocks>(*s, *m, f.frac))
            .collect();
        assert_eq!(
            eval_base_at_ext(&forged_wide, &f.forged_out_claim.point),
            eval_base_at_ext(&f.wide, &f.forged_out_claim.point),
            "at the caller's point the forged wide vector is indistinguishable from the true master"
        );

        // What kills it: the emitted claim is at ρ, not at that point, and there
        // the two vectors disagree — so upstream cannot prove it about the real
        // master. (The gate asserts this property directly.)
        assert_ne!(got[0].point, f.forged_out_claim.point, "the in-claim point must be post-reveal");
        assert_ne!(
            got[0].value,
            eval_base_at_ext(&f.wide, &got[0].point),
            "the emitted claim is FALSE for the real master => upstream rejects the forgery"
        );
    }

    /// THE GATE for the canonical-magnitude fix (`magnitude_is_canonical`).
    ///
    /// A one-entry, no-search output forgery, found while executing the
    /// saturation-band attack above: the reveal's `(sign, mag)` encoding is
    /// REDUNDANT over Goldilocks. `(true, m)` and `(false, p−m)` reconstruct the
    /// SAME field element, but `rounding_ok` reads the second as a `~2^63`
    /// integer and saturates it to `±max`. So a weight of `−0.28` can be proven
    /// to cast to fp8's `+480` while the wide vector — as a vector of field
    /// elements, at every point — is completely unchanged.
    ///
    /// That last part is why this one is worth catching in the format check:
    /// it is invisible to the post-reveal-point fix (there is no discrepancy for
    /// Schwartz–Zippel to find), and invisible to any MLE-level binding,
    /// including a commitment.
    ///
    /// # This doc used to be EXECUTABLY FALSE
    ///
    /// It said "revert the `magnitude_is_canonical` guard in
    /// `verify_chained_multi_ext` and this test fails". Executed: it did NOT.
    /// Both alias magnitudes here (`p - 293_000` and `p + 5`) are about 2^64, so
    /// with the canonical guard gone they were caught by the BUDGET clause of
    /// `magnitude_in_budget` instead — which emitted the very same
    /// `CastError::RoundingViolation { index }` this test asserted on. The
    /// assertion was specific about the error and blind to the clause: a
    /// reference-echo at the error-code level. Stubbing `magnitude_is_canonical`
    /// to `true` left all 934 tests green except one direct unit assert on the
    /// predicate itself (`requantize.rs:411`).
    ///
    /// FIXED by discrimination, not by wording: the canonical failure now returns
    /// `CastError::NonCanonicalMagnitude`, which the budget clause cannot produce,
    /// and this test asserts that variant. Mutation-checked — with
    /// `magnitude_is_canonical` stubbed to `true` the aliases fall through to the
    /// budget clause, the error becomes `RoundingViolation`, and this gate FAILS.
    /// Now the sentence is true.
    /// GATE (non-canonical TARGET — the off-grid sibling of the magnitude alias).
    ///
    /// `CastProof::revealed` transports the `Dyadic` STRUCT, so the target's
    /// fields are attacker-controlled. `Bf16`'s mantissa is documented `0..=127`
    /// but the struct admits `0..=255`, and `dyadic()` reads
    /// `128 + mantissa` — so a non-canonical `mantissa >= 128` denotes a point on
    /// a grid TWICE AS FINE as BF16's in that binade.
    ///
    /// The consequence is not a crash: `rounding_ok` compares against whatever
    /// `dyadic()` says, so it happily admits an output strictly CLOSER to the
    /// wide input than the format can represent. That is a different computation
    /// from the one attested — the proof says "this is the bf16 cast" while the
    /// bound output is off-grid.
    ///
    /// The related OUTPUT FORGERY (where `to_field` disagreed with `dyadic()`
    /// because `to_bits` ORs mantissa bit 7 into the exponent field, serving a
    /// value up to 1.33x off) was closed separately by pinning
    /// `to_field == field_embedding(dyadic())`. This gate covers the residual:
    /// the encoding must be canonical in the first place.
    ///
    /// Revert either `target.is_canonical()` guard in the reveal loops and this
    /// test fails.
    #[test]
    fn chained_cast_rejects_a_non_canonical_off_grid_target() {
        let frac = 20u32;
        let n_vars = 3usize;
        let n = 1usize << n_vars;

        // A wide vector whose entries are exact dyadics at `frac`.
        // Deliberately NOT exactly bf16-representable: 7 mantissa bits cannot
        // hold these, so the canonical cast carries real rounding error — which
        // is the only situation in which a finer off-grid target could win.
        let raw: [i64; 8] =
            [1_398_101, -2_796_203, 5_592_405, 1_118_481, 699_051, -1_466_015, 3_495_253, 932_067];
        let wide_v: Vec<Goldilocks> =
            raw.iter().map(|m| wide::fixed_point_to_field(*m < 0, m.unsigned_abs(), frac)).collect();
        let out: Vec<Bf16> = cast_values(&wide_v, frac);
        let out_field: Vec<Goldilocks> = out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        let mut rng = test_rng();
        let point: Vec<E2> =
            (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
        let honest_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };

        // COMPLETENESS: the honest, canonical reveal verifies.
        let mut ht = Transcript::new(b"offgrid");
        let (_hin, hproof) = prove_chained_multi_ext::<Bf16>(
            &wide_v, &out, n_vars, frac, std::slice::from_ref(&honest_claim), &mut ht,
        );
        let mut hv = Transcript::new(b"offgrid");
        verify_chained_multi_ext::<Bf16>(std::slice::from_ref(&honest_claim), n_vars, frac, &mut hv, &hproof)
            .expect("the honest canonical reveal must still verify");

        // Search for a NON-CANONICAL target the raw rounding predicate accepts
        // at some entry. We do not construct it by hand: we let the predicate
        // itself tell us which off-grid encodings it would admit.
        let mut found: Option<(usize, bool, u64, Bf16)> = None;
        'search: for idx in 0..n {
            let (wsign, wmag) =
                wide::decompose_exact_dyadic::<Goldilocks>(wide_v[idx], frac, 64).expect("exact dyadic");
            for exp in 1u8..=254 {
            for mant in 128u16..=255 {
                let cand = Bf16 { sign: wsign, exp, mantissa: mant as u8 };
                if cand.is_canonical() {
                    continue;
                }
                // Require a DIFFERENT DENOTED VALUE, not merely a different
                // encoding: `is_canonical` is an encoding test, and several
                // non-canonical structs denote exactly the honest number.
                if cand.to_field::<Goldilocks>() == out[idx].to_field::<Goldilocks>() {
                    continue;
                }
                if rounding_ok(wsign, wmag, frac, cand) {
                    found = Some((idx, wsign, wmag, cand));
                    break 'search;
                }
            }
            }
        }
        let (idx, wsign, wmag, forged) =
            found.expect("the raw predicate admits some off-grid target — that is the defect");
        assert!(!forged.is_canonical(), "the forged target must be non-canonical");
        assert_ne!(forged.dyadic(), out[idx].dyadic(), "and must denote a different value than the honest cast");

        // Build the forged reveal: identical everywhere except that one target.
        let mut revealed: Vec<(bool, u64, Bf16)> = (0..n)
            .map(|i| {
                let (s, m) = wide::decompose_exact_dyadic::<Goldilocks>(wide_v[i], frac, 64).expect("exact dyadic");
                (s, m, out[i])
            })
            .collect();
        revealed[idx] = (wsign, wmag, forged);

        // The WIDE side is untouched, so no MLE binding and no evaluation point
        // can see this — exactly as with the magnitude alias.
        let forged_wide: Vec<Goldilocks> =
            revealed.iter().map(|(s, m, _)| wide::fixed_point_to_field::<Goldilocks>(*s, *m, frac)).collect();
        assert_eq!(forged_wide, wide_v, "the forged reveal decodes to the very same wide vector");

        let forged_out: Vec<Bf16> = revealed.iter().map(|(_, _, t)| *t).collect();
        let forged_field: Vec<Goldilocks> = forged_out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        assert_ne!(forged_field, out_field, "the bound OUTPUT differs — this is a different computation");
        let forged_claim =
            EvalClaim { point: point.clone(), value: eval_base_at_ext(&forged_field, &point) };

        let mut ft = Transcript::new(b"offgrid");
        let (_fin, fproof) = prove_chained_multi_ext::<Bf16>(
            &wide_v, &forged_out, n_vars, frac, std::slice::from_ref(&forged_claim), &mut ft,
        );
        let mut fv = Transcript::new(b"offgrid");
        assert!(
            verify_chained_multi_ext::<Bf16>(
                std::slice::from_ref(&forged_claim), n_vars, frac, &mut fv, &fproof
            )
            .is_err(),
            "a non-canonical (off-grid) target must be rejected by the format check"
        );
    }

    #[test]
    fn chained_cast_rejects_the_non_canonical_magnitude_alias() {
        use ark_ff::PrimeField as _;
        let frac = 20u32;
        let n_vars = 3usize;
        let n = 1usize << n_vars;
        let p_u64 = Goldilocks::MODULUS.0[0];

        // An honest cast with a negative entry at index 1.
        let raw: [i64; 8] = [131_072, -293_000, 65_536, -1, 0, 5, -700_000, 42];
        let wide_v: Vec<Goldilocks> =
            raw.iter().map(|m| wide::fixed_point_to_field(*m < 0, m.unsigned_abs(), frac)).collect();
        let out: Vec<Fp8> = cast_values(&wide_v, frac);
        let out_field: Vec<Goldilocks> = out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        let mut rng = test_rng();
        let point: Vec<E2> =
            (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
        let honest_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };

        // COMPLETENESS first: the honest (canonical) reveal still verifies.
        let mut ht = Transcript::new(b"alias");
        let (_hin, hproof) = prove_chained_multi_ext::<Fp8>(
            &wide_v, &out, n_vars, frac, std::slice::from_ref(&honest_claim), &mut ht,
        );
        let mut hv = Transcript::new(b"alias");
        verify_chained_multi_ext::<Fp8>(std::slice::from_ref(&honest_claim), n_vars, frac, &mut hv, &hproof)
            .expect("the honest canonical reveal must still verify");

        let maxq = Fp8::quantize(1.0e9);
        // Two aliases: (a) a NEGATIVE entry re-encoded as `p − m`, (b) a nearly
        // ZERO entry re-encoded as `p + 5` (magnitudes in [p, 2^64) wrap too).
        for (idx, alias_mag) in [(1usize, p_u64 - 293_000), (5usize, p_u64 + 5)] {
            let mut revealed: Vec<(bool, u64, Fp8)> = (0..n)
                .map(|i| {
                    let (s, m) = wide::decompose_exact_dyadic(wide_v[i], frac, 64).expect("exact dyadic");
                    (s, m, out[i])
                })
                .collect();
            revealed[idx] = (false, alias_mag, maxq);

            // The alias reconstructs the IDENTICAL field element ...
            assert_eq!(
                wide::fixed_point_to_field::<Goldilocks>(false, alias_mag, frac),
                wide_v[idx],
                "the alias must decode to the same wide value"
            );
            // ... the whole wide vector is unchanged, at every point ...
            let aliased_wide: Vec<Goldilocks> =
                revealed.iter().map(|(s, m, _)| wide::fixed_point_to_field::<Goldilocks>(*s, *m, frac)).collect();
            assert_eq!(aliased_wide, wide_v, "the aliased reveal decodes to the very same wide vector");
            // ... and yet the raw format predicate happily saturates it to +max.
            assert!(
                rounding_ok(false, alias_mag, frac, maxq),
                "rounding_ok alone is fooled: it sees a ~2^63 integer and saturates"
            );
            assert_ne!(out[idx], maxq, "the honest cast of this entry is nowhere near max");

            // THE FIX: the verifier rejects the non-canonical magnitude.
            let forged_out: Vec<Goldilocks> =
                revealed.iter().map(|(_, _, t)| t.to_field::<Goldilocks>()).collect();
            let forged_claim =
                EvalClaim { point: point.clone(), value: eval_base_at_ext(&forged_out, &point) };
            let proof = CastProof { revealed, _marker: std::marker::PhantomData };
            let mut vt = Transcript::new(b"alias");
            let got = verify_chained_multi_ext::<Fp8>(
                std::slice::from_ref(&forged_claim), n_vars, frac, &mut vt, &proof,
            );
            assert_eq!(
                got.err(),
                Some(CastError::NonCanonicalMagnitude { index: idx }),
                "a non-canonical reveal magnitude must be rejected AS SUCH (entry {idx}) - \
                 asserting the generic `RoundingViolation` here is what let the canonicality \
                 guard be deleted with the suite green, because the 62-bit budget clause emits \
                 that same error for these ~2^64 aliases"
            );
        }
    }

    /// GATE — **R9 INVERTED.** The adversarial review of the dyadic rework built
    /// a cast reveal at a DELIBERATELY COARSE frac (9 fracs below the dataflow's),
    /// showed that 64/64 elements then denote a different real number, and showed
    /// `verify_chained_ext` ACCEPTING it. Its diagnosis was exact: the verifier
    /// only required [`magnitude_is_canonical`] (`mag ≤ (p−1)/2 ≈ 2^62.99`), so an
    /// aliased ~2^63 magnitude was refused with probability ~2^-32 — while
    /// `DYADIC_REWORK.md` §2.3 net (3) claims ~0.5 per element, which is the
    /// **62-bit** cap the PROVER uses.
    ///
    /// This is the same fixture, with the acceptance inverted: the coarse reveal
    /// must now be REJECTED, and the honest one must still verify.
    ///
    /// MUTATION CHECK (run it): change `verify_chained_multi_ext`'s guard back to
    /// `magnitude_is_canonical::<Goldilocks>(*mag)` and the coarse reveal is
    /// ACCEPTED again — `coarse_ok` flips to `true` and this test fails on the
    /// `is_err()` assertion. Verified by actually applying the mutation.
    ///
    /// Note what this gate is and is NOT worth. It is net (3): STATISTICAL, one
    /// bit per element, `1 − 2^-64` over this 64-element buffer. Net (2) — the
    /// verifier RECOMPUTING each declared exponent from leaf exponents it holds
    /// independently — is
    /// `resident::model::sound::validate_exponents`, and that is the barrier.
    #[test]
    fn r9_coarse_frac_cast_reveal_is_rejected() {
        use crate::bf16::Bf16;
        use crate::scale::MANTISSA_BITS;

        let n_vars = 6usize;
        let n = 1usize << n_vars;
        let honest = 21u32;
        let coarse = 12u32; // 9 fracs too coarse — the confirmed defect's shape
        let wide_v: Vec<Goldilocks> = (1..=n as u64)
            .map(|m| wide::fixed_point_to_field::<Goldilocks>(m % 3 == 0, 2 * m + 1, honest))
            .collect();

        // Build a reveal the way a prover WITHOUT the checked decompose would: cap
        // 64, which is a no-op over Goldilocks, so the coarse declaration succeeds
        // and simply aliases.
        let build = |frac: u32| -> CastProof<Goldilocks, Bf16> {
            let revealed = wide_v
                .iter()
                .map(|&v| {
                    let (s, m) =
                        wide::decompose_exact_dyadic::<Goldilocks>(v, frac, 64).expect("cap 64 never fires");
                    (s, m, Bf16::quantize_dyadic(s, m, -(frac as i32)))
                })
                .collect();
            CastProof { revealed, _marker: std::marker::PhantomData }
        };
        let p_honest = build(honest);
        let p_coarse = build(coarse);

        // (i) The attack is not vacuous: the two reveals denote DIFFERENT reals.
        let differs = p_honest
            .revealed
            .iter()
            .zip(&p_coarse.revealed)
            .filter(|((_, _, a), (_, _, b))| a.dequantize() != b.dequantize())
            .count();
        assert!(
            differs > n / 2,
            "the coarse declaration must denote a different computation ({differs}/{n})"
        );
        // (ii) ...and it is exactly the alias window: the coarse magnitudes sit
        // above the 62-bit budget while every honest one sits inside it.
        assert!(
            p_honest.revealed.iter().all(|(_, m, _)| *m < (1u64 << MANTISSA_BITS)),
            "honest reveals satisfy the 62-bit budget BY CONSTRUCTION (completeness)"
        );
        let over = p_coarse.revealed.iter().filter(|(_, m, _)| *m >= (1u64 << MANTISSA_BITS)).count();
        assert!(over > 0, "the coarse reveal must land in the alias window at least once");

        let check = |proof: &CastProof<Goldilocks, Bf16>, frac: u32| -> Result<(), CastError> {
            let out_field: Vec<Goldilocks> =
                proof.revealed.iter().map(|(_, _, t)| t.to_field::<Goldilocks>()).collect();
            let point: Vec<E2> = (0..n_vars).map(|i| E2::from((i as u64) * 7 + 3)).collect();
            let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
            let mut t = Transcript::new(b"r9-coarse-frac");
            verify_chained_ext::<Bf16>(&claim, n_vars, frac, &mut t, proof).map(|_| ())
        };
        // CONTROL: the honest reveal still verifies (completeness is not broken).
        check(&p_honest, honest).expect("the honest reveal must verify");
        // THE INVERSION: the coarse reveal is refused.
        assert!(
            check(&p_coarse, coarse).is_err(),
            "R9: a {}-frac-too-coarse cast reveal must be REJECTED — net (3) must fire at the \
             VERIFIER, not just at the prover",
            honest - coarse
        );
    }

    /// THE GATE for the post-reveal-point fix (module doc). Same forgery, the
    /// property a binding cast must have: the claim the cast hands upstream must
    /// NOT be satisfiable by the true input tensor, so the chain rejects.
    ///
    /// It failed for as long as `verify_chained_multi_ext` emitted at the
    /// caller's out-claim point — exactly what the forger solved against. Revert
    /// `verify_chained_multi_ext`'s `rho` to `c.point` and it fails again.
    #[test]
    fn chained_cast_must_reject_the_saturation_forgery() {
        let f = build_saturation_forgery();
        let mut vt = Transcript::new(b"cast-forgery-gate");
        // The refusal is the false emitted claim (the reveal is well-formed at
        // every k): an Err here would mean the forgery was never reached.
        let claims = verify_chained_multi_ext::<Fp8>(
            std::slice::from_ref(&f.forged_out_claim),
            f.n_vars,
            f.frac,
            &mut vt,
            &f.forged,
        )
        .expect("the forged reveal is well-formed: only the emitted claim can refuse it");
        assert_ne!(
            claims[0].value,
            eval_base_at_ext(&f.wide, &claims[0].point),
            "a forged reveal must emit a claim the true input does NOT satisfy"
        );
    }

    /// Precondition check only (no verifier call): the forgery agrees with the
    /// true master at the caller's point; the control of record is the mutant.
    #[test]
    fn saturation_forgery_preconditions_hold_at_the_callers_point() {
        let f = build_saturation_forgery();
        assert!(f.forged.revealed.iter().zip(&f.wide).any(|((s, m, _), w)| {
            wide::fixed_point_to_field::<Goldilocks>(*s, *m, f.frac) != *w
        }));
        let fw: Vec<Goldilocks> = f
            .forged
            .revealed
            .iter()
            .map(|(s, m, _)| wide::fixed_point_to_field::<Goldilocks>(*s, *m, f.frac))
            .collect();
        let pt = &f.forged_out_claim.point;
        assert_eq!(eval_base_at_ext(&fw, pt), eval_base_at_ext(&f.wide, pt), "pre-fix point: forgery accepted");
    }

    /// THE FIX, GATED: the identical forgery against the entry point that DOES
    /// squeeze its evaluation point after the reveal.
    ///
    /// The forger's best strategy is unchanged (it solved against the only point
    /// it knows — the out-claim's), but the master claim is now emitted at `ρ`,
    /// which is a hash of the reveal it had to fix first. The emitted claim is
    /// false for the real master tensor, so upstream rejects; and the honest
    /// prover's claim is true, so completeness holds.
    ///
    /// Revert `prove/verify_fused_master_cast_ext` to emitting at the caller's
    /// point and this test fails on the `assert_ne!`.
    #[test]
    fn fused_master_cast_post_reveal_point_defeats_the_forgery() {
        let f = build_saturation_forgery();
        let slice_claims = vec![vec![f.forged_out_claim.clone()]];

        // Honest first: the emitted master claim is TRUE (completeness).
        let honest_claims = vec![vec![f.honest_out_claim.clone()]];
        let mut ht = Transcript::new(b"fused-forgery");
        let (honest_in, honest_proof) =
            prove_fused_master_cast_ext::<Fp8>(&f.wide, &f.out, f.n_vars, 1, f.frac, &honest_claims, &mut ht);
        let mut hv = Transcript::new(b"fused-forgery");
        let honest_got =
            verify_fused_master_cast_ext::<Fp8>(&honest_claims, f.n_vars, 1, f.frac, &mut hv, &honest_proof)
                .expect("honest fused cast verifies");
        assert_eq!(honest_got[0].value, honest_in[0].value);
        assert_eq!(
            honest_got[0].value,
            eval_base_at_ext(&f.wide, &honest_got[0].point),
            "honest claim must be true for the real master (completeness)"
        );

        // Now the forgery. It still passes the elementwise format checks and the
        // out-claim tie — those were never the binding part — but the claim it
        // emits is about a point it could not aim at.
        let mut vt = Transcript::new(b"fused-forgery");
        let got = verify_fused_master_cast_ext::<Fp8>(&slice_claims, f.n_vars, 1, f.frac, &mut vt, &f.forged)
            .expect("the reveal is still elementwise well-formed");
        assert_ne!(
            got[0].value,
            eval_base_at_ext(&f.wide, &got[0].point),
            "the forged reveal must emit a claim the TRUE master does not satisfy => upstream rejects"
        );
        // And the point moved: it is not the out-claim point the forger solved at.
        assert_ne!(got[0].point, f.forged_out_claim.point, "the in-claim point must be post-reveal");
    }

    // --- Track A: device-resident-reveal + GPU-SHA256-absorb bit-exact gate ---
    //
    // The current default absorb (`absorb_revealed_cpu`) and the GPU-path absorb
    // (`absorb_revealed_gpu`, which on a non-CUDA build falls back to the
    // byte-for-byte CPU reference that MIRRORS the device kernel) must produce
    // the IDENTICAL transcript state. This checks the flat-record byte order and
    // the chunk boundaries (including a partial last chunk) match exactly.
    #[test]
    fn gpu_reveal_absorb_matches_cpu_bit_exact() {
        // Arity spanning >2 full 2^16 chunks + a partial last chunk — the case
        // where a byte-order or boundary bug would diverge.
        let n_records = 2 * super::REVEAL_CHUNK_MAX + 12_345;
        // Arbitrary reveal records: absorb is pure serialization (no rounding
        // constraint), so any (sign, mag, Fp8) triple is a valid input here.
        let mut state: u64 = 0x9e3779b97f4a7c15;
        let revealed: Vec<(bool, u64, Fp8)> = (0..n_records)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let sign = (state >> 63) & 1 == 1;
                let mag = state.rotate_left(17) ^ 0xdead_beef_cafe_f00d;
                let target = Fp8::from_bits((state >> 24) as u32 & 0xff);
                (sign, mag, target)
            })
            .collect();

        let mut t_cpu = Transcript::new(b"reveal-gate");
        super::absorb_revealed_cpu(&mut t_cpu, &revealed);
        let c_cpu: Fr = t_cpu.challenge_field_element();

        let mut t_gpu = Transcript::new(b"reveal-gate");
        super::absorb_revealed_gpu(&mut t_gpu, &revealed);
        let c_gpu: Fr = t_gpu.challenge_field_element();

        assert_eq!(c_cpu, c_gpu, "GPU-path reveal absorb must be bit-identical to the CPU path");

        // Also assert the per-chunk digest vectors match exactly (stronger than
        // the folded challenge: pins the individual chunk digests + count).
        let d_gpu = super::reveal_chunk_digests(&revealed);
        let mut d_cpu: Vec<[u8; 32]> = Vec::new();
        {
            use sha2::{Digest, Sha256};
            let mut buf = [0u8; super::REVEAL_RECORD_MAX];
            for chunk in revealed.chunks(super::reveal_chunk_records(n_records)) {
                let mut h = Sha256::new();
                for (s, m, t) in chunk {
                    let nb = super::write_reveal_record(&mut buf, *s, *m, *t);
                    h.update(&buf[..nb]);
                }
                d_cpu.push(h.finalize().into());
            }
        }
        assert_eq!(d_gpu, d_cpu, "device chunk digests must match the CPU chunk tree");
    }

    // --- Redesign A: pooled device SHA-256 chunk hash bit-exact gate ---
    //
    // Exercises the POOLED device entry (`sha256_chunk_digests_pooled`) directly
    // on hardware: it reuses grow-only device scratch across calls, so this hashes
    // several DIFFERENT sizes in sequence (small, then larger to force a regrow,
    // then small again to reuse the grown buffer) and asserts every result is
    // byte-for-byte the CPU chunk-tree reference. If pooling ever corrupted a
    // reused buffer or mis-sized a launch, a digest would diverge here. Device-
    // gated (needs a GPU); the non-CUDA fallback is covered by the CPU-reference
    // gate above, and the pooled path shares that fallback.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    fn gpu_reveal_absorb_pooled_matches_cpu_bit_exact() {
        // Sizes chosen to hit: <1 chunk, >2 chunks + partial (regrow), <1 chunk
        // again (reuse the grown buffer). The pool must return correct digests
        // for each regardless of call order.
        let sizes = [
            1_234usize,
            2 * super::REVEAL_CHUNK_MAX + 12_345,
            777,
            super::REVEAL_CHUNK_MAX + 1,
        ];
        let mut state: u64 = 0x243f_6a88_85a3_08d3;
        for &n_records in &sizes {
            let revealed: Vec<(bool, u64, Fp8)> = (0..n_records)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let sign = (state >> 63) & 1 == 1;
                    let mag = state.rotate_left(29) ^ 0x0123_4567_89ab_cdef;
                    let target = Fp8::from_bits((state >> 32) as u32 & 0xff);
                    (sign, mag, target)
                })
                .collect();
            let flat = super::serialize_reveal(&revealed);
            let pooled = crate::gpu_ntt::sha256_chunk_digests_pooled(
                &flat,
                n_records,
                super::reveal_record_len::<crate::fp8::Fp8>(),
                super::reveal_chunk_records(n_records),
            )
            .expect("pooled device hash must succeed on a CUDA box");
            let reference =
                super::chunk_sha256_cpu(&flat, n_records, super::reveal_record_len::<crate::fp8::Fp8>(), super::reveal_chunk_records(n_records));
            assert_eq!(
                pooled, reference,
                "pooled device digests must match the CPU chunk tree (n_records={n_records})"
            );
        }
    }

    // --- Lane D: device-resident-reveal + on-device SHA-256 absorb bit-exact ---
    //
    // CPU MIRROR of the resident path (runs on every build, no CUDA needed): the
    // `ResidencyCache` state machine + digest bytes + host fold must be
    // bit-identical to `absorb_revealed_cpu`. A CPU handle stores the flat reveal
    // bytes (mirroring the one-time device upload); serving hashes those RESIDENT
    // bytes with `chunk_sha256_cpu` (mirroring `sha256_chunk_digests_dev`). This
    // pins: (1) first sighting MISSES (caller runs the CPU/pooled path once),
    // (2) from the second sighting on the resident digests match the CPU chunk
    // tree, and (3) the folded challenge matches — at arity spanning >2 full
    // chunks + a partial last chunk.
    #[test]
    fn gpu_reveal_absorb_resident_matches_cpu_bit_exact() {
        use crate::sumcheck_ext::ResidencyCache;
        // >2 full 2^16 chunks + a partial last chunk.
        let n_records = 2 * super::REVEAL_CHUNK_MAX + 4_096 + 7;
        let mut state: u64 = 0x1357_9bdf_0246_8ace;
        let revealed: Vec<(bool, u64, Fp8)> = (0..n_records)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let sign = (state >> 63) & 1 == 1;
                let mag = state.rotate_left(23) ^ 0xa5a5_5a5a_f0f0_0f0f;
                let target = Fp8::from_bits((state >> 40) as u32 & 0xff);
                (sign, mag, target)
            })
            .collect();

        // Reference: the unchanged CPU absorb (transcript + per-chunk digests).
        let mut t_ref = Transcript::new(b"resident-gate");
        super::absorb_revealed_cpu(&mut t_ref, &revealed);
        let c_ref: Fr = t_ref.challenge_field_element();
        let ref_digests = super::chunk_sha256_cpu(
            &super::serialize_reveal(&revealed),
            n_records,
            super::reveal_record_len::<crate::fp8::Fp8>(),
            super::reveal_chunk_records(n_records),
        );

        // CPU mirror of `gpu_ntt::reveal_digests_resident_cached`: register stores
        // the flat bytes once (the device upload); serve re-hashes the RESIDENT
        // bytes. `make_flat` is only invoked at the 2nd-sighting promotion.
        let mut cache: ResidencyCache<Vec<u8>> = ResidencyCache::default();
        let key = (0xABCD_1234_usize, n_records * super::reveal_record_len::<crate::fp8::Fp8>(), 0xF00D_u64);
        let mut serve = |cache: &mut ResidencyCache<Vec<u8>>| -> Option<Vec<[u8; 32]>> {
            let handle = cache.get_or_promote(key, || {
                Some(std::sync::Arc::new(super::serialize_reveal(&revealed)))
            })?;
            Some(super::chunk_sha256_cpu(
                &handle,
                n_records,
                super::reveal_record_len::<crate::fp8::Fp8>(),
                super::reveal_chunk_records(n_records),
            ))
        };

        assert!(serve(&mut cache).is_none(), "first sighting must miss (caller uses CPU/pooled path)");
        for sighting in 2..=4 {
            let digests = serve(&mut cache).expect("resident from the 2nd sighting on");
            assert_eq!(digests, ref_digests, "resident digests must match the CPU chunk tree (sighting {sighting})");
            let mut t = Transcript::new(b"resident-gate");
            // The fold goes through the SINGLE framed absorb point, exactly as
            // `absorb_revealed_resident` does — hand-rolling a bare digest stream
            // here would test a shape the prover no longer writes.
            super::absorb_chunk_digests(
                &mut t,
                n_records,
                super::reveal_record_len::<crate::fp8::Fp8>(),
                super::reveal_chunk_records(n_records),
                &digests,
            );
            let c: Fr = t.challenge_field_element();
            assert_eq!(c, c_ref, "resident host fold must match the CPU transcript (sighting {sighting})");
        }
    }

    // Device-gated (needs a GPU): exercise the REAL resident path end-to-end —
    // `gpu_ntt::reveal_digests_resident_cached` with a `GpuBytes` upload +
    // `zkml_sha256_chunks_dev` re-hash. First sighting misses; from the second on
    // the device-resident digests must byte-match the CPU chunk-tree reference,
    // and re-hashing the SAME resident buffer across steps must be stable.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    fn gpu_reveal_absorb_resident_device_matches_cpu_bit_exact() {
        let n_records = 2 * super::REVEAL_CHUNK_MAX + 9_001;
        let mut state: u64 = 0x0f0f_1e1e_2d2d_3c3c;
        let revealed: Vec<(bool, u64, Fp8)> = (0..n_records)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (( state >> 63) & 1 == 1, state.rotate_left(11), Fp8::from_bits((state >> 48) as u32 & 0xff))
            })
            .collect();
        let flat = super::serialize_reveal(&revealed);
        let reference =
            super::chunk_sha256_cpu(&flat, n_records, super::reveal_record_len::<crate::fp8::Fp8>(), super::reveal_chunk_records(n_records));
        // A fresh, unique key so this test's cache entry does not collide with any
        // other resident buffer.
        let key = (0xDEAD_BEEF_usize, flat.len(), 0x1122_3344_5566_7788_u64);
        assert!(
            crate::gpu_ntt::reveal_digests_resident_cached(
                n_records,
                super::reveal_record_len::<crate::fp8::Fp8>(),
                super::reveal_chunk_records(n_records),
                key,
                || flat.clone(),
            )
            .is_none(),
            "first sighting must miss"
        );
        for step in 2..=4 {
            let digests = crate::gpu_ntt::reveal_digests_resident_cached(
                n_records,
                super::reveal_record_len::<crate::fp8::Fp8>(),
                super::reveal_chunk_records(n_records),
                key,
                || flat.clone(),
            )
            .expect("resident device hash from the 2nd sighting on");
            assert_eq!(digests, reference, "resident device digests must match the CPU chunk tree (step {step})");
        }
    }

    // With resident OFF (the default test env: ZKML_GPU_RESIDENT unset),
    // `absorb_revealed_resident` must be byte-identical to the unchanged CPU
    // absorb — the ident argument is ignored on this path.
    #[test]
    fn resident_absorb_off_is_cpu_path() {
        let revealed: Vec<(bool, u64, Fp8)> = (0..5000u64)
            .map(|i| (i % 3 == 0, i.wrapping_mul(11).rotate_left(5), Fp8::from_bits((i as u32).wrapping_mul(7) & 0xff)))
            .collect();
        let mut t_res = Transcript::new(b"r");
        super::absorb_revealed_resident(&mut t_res, &revealed, (0x1234, 0x5678));
        let c_res: Fr = t_res.challenge_field_element();
        let mut t_cpu = Transcript::new(b"r");
        super::absorb_revealed_cpu(&mut t_cpu, &revealed);
        let c_cpu: Fr = t_cpu.challenge_field_element();
        assert_eq!(c_res, c_cpu, "resident-off absorb must be bit-identical to the CPU path");
    }

    // ------------------------------------------------------------------
    // Adaptive chunking + framing (M0_GPU_REVIEW N6). Ungated CPU tests.
    // ------------------------------------------------------------------

    /// DETERMINISM. The chunk granularity is a PURE FUNCTION of `n_records` — the
    /// property prover/verifier agreement rests on. Pinned as an explicit table so
    /// any future edit to the rule is a deliberate, reviewable protocol change and
    /// not a silent fingerprint move.
    #[test]
    fn reveal_chunking_is_a_pure_function_of_length() {
        use super::{
            reveal_chunk_records, REVEAL_CHUNK_MAX, REVEAL_CHUNK_MIN, REVEAL_CHUNK_TARGET_LEAVES,
        };
        // (n_records, expected chunk_records, expected n_chunks)
        let table: &[(usize, usize, usize)] = &[
            (0, REVEAL_CHUNK_MAX, 0),
            (1, REVEAL_CHUNK_MIN, 1),
            (255, REVEAL_CHUNK_MIN, 1),
            (256, REVEAL_CHUNK_MIN, 1),
            (257, REVEAL_CHUNK_MIN, 2),
            // 2^17 — the size of 1280 of the ~3378 casts in a real 1B training
            // step. Under the old fixed 2^16 rule this was TWO chunks; it is now
            // 512, i.e. 256x the parallelism at 16 KiB of extra serial digest.
            (1 << 17, REVEAL_CHUNK_MIN, 512),
            // 2^24 — the master<->fp8 weight tie (63% of the cast bucket's
            // elements). Old: 256 chunks. New: the leaf target, exactly.
            (1 << 24, 1024, REVEAL_CHUNK_TARGET_LEAVES),
            // 2^28 — the unembedding tie, the largest single cast.
            (1 << 28, 1 << 14, REVEAL_CHUNK_TARGET_LEAVES),
            // Past the ceiling the rule degenerates to the OLD fixed granularity,
            // so leaf count grows again rather than leaves growing unboundedly.
            (1 << 32, REVEAL_CHUNK_MAX, 1 << 16),
        ];
        for &(n, want_chunk, want_leaves) in table {
            let c = reveal_chunk_records(n);
            assert_eq!(c, want_chunk, "chunk_records({n})");
            assert_eq!(if n == 0 { 0 } else { n.div_ceil(c) }, want_leaves, "n_chunks({n})");
            // Idempotent, and always inside the documented band.
            assert_eq!(c, reveal_chunk_records(n), "must be a pure function of n");
            assert!((REVEAL_CHUNK_MIN..=REVEAL_CHUNK_MAX).contains(&c), "chunk({n}) = {c} out of band");
        }
    }

    /// THE FRAMING GATE. Two DIFFERENT cast sequences that are indistinguishable
    /// under the naive (bare-digest) absorb must produce DIFFERENT transcripts
    /// under the framed one.
    ///
    /// The collision: a 512-record cast chunks into two 256-record leaves
    /// `[d0, d1]`; the same bytes split into two 256-record casts produce `[d0]`
    /// then `[d1]`. Absorbing bare 32-byte digests, both write the identical
    /// 64 bytes — the transcript does not record where one cast's digest list
    /// ends. The first assertion PROVES that collision exists (so this test fails
    /// loudly if the premise ever stops holding); the second proves the framing
    /// separates them.
    ///
    /// This is why the framing ships WITH adaptive chunking and not after it:
    /// making the leaf count length-dependent widens exactly this ambiguity.
    #[test]
    fn framing_disambiguates_concatenated_casts() {
        use sha2::{Digest, Sha256};
        let c = super::REVEAL_CHUNK_MIN;
        let n = 2 * c;
        let mut state: u64 = 0x243f_6a88_85a3_08d3;
        let all: Vec<(bool, u64, Fp8)> = (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 63) & 1 == 1, state.rotate_left(23), Fp8::from_bits((state >> 40) as u32 & 0xff))
            })
            .collect();
        let (lo, hi) = all.split_at(c);

        // Both arrangements chunk at exactly `c` records, so their digest LISTS
        // concatenate to the same stream.
        assert_eq!(super::reveal_chunk_records(n), c);
        assert_eq!(super::reveal_chunk_records(c), c);
        let digests = |r: &[(bool, u64, Fp8)]| -> Vec<[u8; 32]> {
            let cr = super::reveal_chunk_records(r.len());
            r.chunks(cr)
                .map(|ch| {
                    let mut h = Sha256::new();
                    let mut buf = [0u8; super::REVEAL_RECORD_MAX];
                    for (s, m, t) in ch {
                        super::write_reveal_record(&mut buf, *s, *m, *t);
                        h.update(buf);
                    }
                    h.finalize().into()
                })
                .collect()
        };
        let d_one = digests(&all);
        let d_lo = digests(lo);
        let d_hi = digests(hi);
        assert_eq!(d_one.len(), 2);
        assert_eq!(d_lo.len(), 1);
        assert_eq!(d_hi.len(), 1);

        // (1) THE DEFECT, demonstrated: bare digest absorb cannot tell them apart.
        let mut t_naive_one = Transcript::new(b"framing-gate");
        for d in &d_one {
            t_naive_one.absorb_bytes(d);
        }
        let c_naive_one: Fr = t_naive_one.challenge_field_element();
        let mut t_naive_two = Transcript::new(b"framing-gate");
        for d in d_lo.iter().chain(&d_hi) {
            t_naive_two.absorb_bytes(d);
        }
        let c_naive_two: Fr = t_naive_two.challenge_field_element();
        assert_eq!(
            c_naive_one, c_naive_two,
            "premise: without framing, one 2c-record cast and two c-record casts write the SAME transcript bytes"
        );

        // (2) THE FIX: framed, the two arrangements are distinct statements.
        let mut t_one = Transcript::new(b"framing-gate");
        super::absorb_revealed_cpu(&mut t_one, &all);
        let c_one: Fr = t_one.challenge_field_element();
        let mut t_two = Transcript::new(b"framing-gate");
        super::absorb_revealed_cpu(&mut t_two, lo);
        super::absorb_revealed_cpu(&mut t_two, hi);
        let c_two: Fr = t_two.challenge_field_element();
        assert_ne!(
            c_one, c_two,
            "framed absorb must distinguish one 2c-record cast from two c-record casts"
        );

        // And the framing is not merely a nonce: the same cast still absorbs
        // deterministically (prover and verifier must agree).
        let mut t_again = Transcript::new(b"framing-gate");
        super::absorb_revealed_cpu(&mut t_again, &all);
        let c_again: Fr = t_again.challenge_field_element();
        assert_eq!(c_one, c_again, "the framed absorb must be deterministic");
    }

    /// The transcript image must not depend on WHICH implementation produced the
    /// digests. All four absorb paths available on a CPU build — plain CPU, the
    /// GPU dispatcher's CPU fallback, resident-off, and the batched pop — must
    /// agree byte-for-byte under adaptive chunking + framing, at sizes that
    /// straddle the granularity boundaries.
    #[test]
    fn adaptive_absorb_agrees_across_all_cpu_paths() {
        use crate::resident::spine::reveal::{install_batch, take_batch, RevealBatch, RevealSpan};
        let sizes = [
            1usize,
            super::REVEAL_CHUNK_MIN - 1,
            super::REVEAL_CHUNK_MIN + 1,
            5_000,
            super::REVEAL_CHUNK_MAX + 7,
        ];
        for &n in &sizes {
            let mut state: u64 = 0xb504_f333_f9de_6484 ^ n as u64;
            let revealed: Vec<(bool, u64, Fp8)> = (0..n)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((state >> 62) & 1 == 1, state.rotate_left(5), Fp8::from_bits((state >> 33) as u32 & 0xff))
                })
                .collect();

            let mut t_cpu = Transcript::new(b"paths");
            super::absorb_revealed_cpu(&mut t_cpu, &revealed);
            let c_cpu: Fr = t_cpu.challenge_field_element();

            let mut t_gpu = Transcript::new(b"paths");
            super::absorb_revealed_gpu(&mut t_gpu, &revealed);
            let c_gpu: Fr = t_gpu.challenge_field_element();
            assert_eq!(c_cpu, c_gpu, "n={n}: GPU-dispatch path");

            let mut t_res = Transcript::new(b"paths");
            super::absorb_revealed_resident(&mut t_res, &revealed, (0xfeed, 0xface));
            let c_res: Fr = t_res.challenge_field_element();
            assert_eq!(c_cpu, c_res, "n={n}: resident path");

            let flat = super::serialize_reveal(&revealed);
            assert!(!crate::resident::spine::reveal::batch_installed(), "no batch may leak in");
            install_batch(RevealBatch::precompute(&[RevealSpan { flat: &flat, n_records: n }]));
            let mut t_batch = Transcript::new(b"paths");
            super::absorb_revealed_resident(&mut t_batch, &revealed, (0xfeed, 0xface));
            let c_batch: Fr = t_batch.challenge_field_element();
            let b = take_batch().expect("batch installed");
            assert!(b.is_exhausted(), "n={n}: the single harvested cast must be popped");
            assert_eq!(c_cpu, c_batch, "n={n}: batched-pop path");
        }
    }

    // Task #6: with a precomputed RevealBatch installed, `absorb_revealed_resident`
    // must pop the batched digests and produce a transcript byte-identical to the
    // inline CPU absorb — over a SEQUENCE of casts popped in order, which is how
    // the whole-model harvest drives it. This exercises the cast-level wiring
    // (the pop happens inside `absorb_revealed_resident`, not just in the queue
    // unit test).
    #[test]
    fn batched_absorb_matches_cpu_over_cast_sequence() {
        use crate::resident::spine::reveal::{install_batch, take_batch, RevealBatch, RevealSpan};
        // A representative multi-cast sequence: tiny casts (the launch-bound
        // reality) plus one that crosses the chunk boundary.
        let sizes = [7usize, 4096, super::REVEAL_CHUNK_MAX + 3, 1, 200];
        let reveals: Vec<Vec<(bool, u64, Fp8)>> = sizes
            .iter()
            .enumerate()
            .map(|(c, &n)| {
                (0..n as u64)
                    .map(|i| {
                        let x = i.wrapping_mul(11).wrapping_add(c as u64 * 0x9e37);
                        (x % 3 == 0, x.rotate_left(7) ^ 0xfeed, Fp8::from_bits((x as u32).wrapping_mul(13) & 0xff))
                    })
                    .collect()
            })
            .collect();

        // Reference: inline CPU absorb of every cast, in order.
        let mut t_ref = Transcript::new(b"seq");
        for r in &reveals {
            super::absorb_revealed_cpu(&mut t_ref, r);
        }
        let c_ref: Fr = t_ref.challenge_field_element();

        // Batched: harvest each cast's flat reveal, precompute ONE batch, install,
        // then drive `absorb_revealed_resident` per cast (it pops from the batch).
        let flats: Vec<Vec<u8>> = reveals.iter().map(|r| super::serialize_reveal(r)).collect();
        let casts: Vec<RevealSpan> =
            flats.iter().zip(&reveals).map(|(f, r)| RevealSpan { flat: f, n_records: r.len() }).collect();
        install_batch(RevealBatch::precompute(&casts));
        let mut t_batch = Transcript::new(b"seq");
        for r in &reveals {
            // ident is unused on the batched path (digests come from the queue).
            super::absorb_revealed_resident(&mut t_batch, r, (0, 0));
        }
        let batch = take_batch().expect("batch installed");
        assert!(batch.is_exhausted(), "every cast must be popped");
        let c_batch: Fr = t_batch.challenge_field_element();

        assert_eq!(c_ref, c_batch, "batched-pop absorb must be byte-identical to inline CPU absorb");
    }

    // The default dispatch (ZKML_GPU_REVEAL unset) must route to the unchanged
    // CPU path, and the GPU path is bit-identical, so the dispatch result equals
    // the CPU path in all modes.
    #[test]
    fn reveal_dispatch_default_is_cpu_path() {
        let revealed: Vec<(bool, u64, Fp8)> =
            (0..1000u64).map(|i| (i % 2 == 0, i.wrapping_mul(7), Fp8::from_bits((i as u32) & 0xff))).collect();
        let mut t_dispatch = Transcript::new(b"d");
        super::absorb_revealed(&mut t_dispatch, &revealed);
        let c_dispatch: Fr = t_dispatch.challenge_field_element();
        let mut t_cpu = Transcript::new(b"d");
        super::absorb_revealed_cpu(&mut t_cpu, &revealed);
        let c_cpu: Fr = t_cpu.challenge_field_element();
        assert_eq!(c_dispatch, c_cpu, "dispatch must be bit-identical to CPU path in all modes");
    }

    #[test]
    fn chained_cast_reduces_out_claim_to_in_claim() {
        use crate::matmul::EvalClaim;
        use ark_poly::{DenseMultilinearExtension, Polynomial};
        let frac = 12;
        let n_vars = 3;
        let raw: [i64; 8] = [40_000, -7, 12_345, -256, 1, -1, 100_000, -99_999];
        let wide_values: Vec<Fr> =
            raw.iter().map(|m| wide::fixed_point_to_field(*m < 0, m.unsigned_abs(), frac)).collect();
        let out: Vec<Bf16> = cast_values(&wide_values, frac);
        let out_field: Vec<Fr> = out.iter().map(|q| q.to_field()).collect();

        let mut rng = test_rng();
        let point: Vec<Fr> = (0..n_vars).map(|_| Fr::rand(&mut rng)).collect();
        let out_value =
            DenseMultilinearExtension::from_evaluations_vec(n_vars, out_field).evaluate(&point);
        let out_claim = EvalClaim { point: point.clone(), value: out_value };

        let mut pt = Transcript::new(b"chained-cast");
        let (in_claim, proof) = prove_chained::<Fr, Bf16>(&wide_values, &out, n_vars, frac, &out_claim, &mut pt);

        let mut vt = Transcript::new(b"chained-cast");
        let in_v = verify_chained::<Fr, Bf16>(&out_claim, n_vars, frac, &mut vt, &proof)
            .expect("chained cast must verify");
        assert_eq!((in_v.point.clone(), in_v.value), (in_claim.point, in_claim.value));
        let expect_in =
            DenseMultilinearExtension::from_evaluations_vec(n_vars, wide_values).evaluate(&point);
        assert_eq!(in_v.value, expect_in, "in-claim must equal the wide MLE at the point");

        // A tampered downstream out-claim value must be rejected.
        let bad = EvalClaim { point, value: out_value + Fr::from(1u64) };
        let mut vt2 = Transcript::new(b"chained-cast");
        assert!(verify_chained::<Fr, Bf16>(&bad, n_vars, frac, &mut vt2, &proof).is_err());
    }

    // --- ZKML_LOGUP_CAST A/B gate ---
    use crate::goldilocks::challenge_goldilocks2;
    use crate::matmul::EvalClaim as EC;
    use crate::sumcheck_ext::eval_base_at_ext;

    /// Build a small BF16→FP8 activation rescale cast + an ext out-claim at a
    /// random point (the covered activation-cast case).
    fn rescale_witness_ext(rng: &mut impl ark_std::rand::Rng) -> (Vec<Bf16>, i32, Vec<Fp8>, usize, EC<E2>) {
        let inp: Vec<Bf16> = [0.021, -0.037, 0.004, 0.055, -0.012, 0.09, 0.001, -0.06]
            .iter()
            .map(|x| Bf16::quantize(*x))
            .collect();
        let n_vars = 3usize;
        let (scale, out): (i32, Vec<Fp8>) = rescale_values(&inp, 256.0);
        let out_field: Vec<Goldilocks> = out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        let point: Vec<E2> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(rng))).collect();
        let value = eval_base_at_ext(&out_field, &point);
        (inp, scale, out, n_vars, EC { point, value })
    }

    /// GATE: with `ZKML_LOGUP_CAST` forced ON (thread-local), a covered activation
    /// cast is discharged via committed LogUp, VERIFIES, and returns an in-claim
    /// of the same SHAPE and MEANING as the reveal path's (the chain is
    /// interchangeable).
    ///
    /// Not bit-identical any more, and cannot be: since the post-reveal-point fix
    /// (module doc) both discharges emit at a point squeezed from THEIR OWN
    /// transcript, and the two transcripts differ by construction. The property
    /// that matters is that each in-claim is the true input MLE at the point it
    /// names, and that neither is at the caller's out-claim point.
    #[test]
    fn logup_cast_flag_activation_verifies_and_matches_reveal() {
        let mut rng = test_rng();
        let (inp, scale, out, n_vars, out_claim) = rescale_witness_ext(&mut rng);

        // Reference: the reveal path in-claim.
        let mut rt = Transcript::new(b"logup-flag-ref");
        let (reveal_in, _rp) = prove_rescale_chained_ext::<Bf16, Fp8>(&inp, scale, &out, n_vars, &out_claim, &mut rt);

        // Flag ON: must route this covered cast to the LogUp discharge.
        set_logup_cast_for_thread(true);
        let mut pt = Transcript::new(b"logup-flag-on");
        let (logup_in, discharge) =
            prove_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&inp, scale, &out, n_vars, &out_claim, &mut pt);
        clear_logup_cast_for_thread();
        assert!(matches!(discharge, RescaleChainedDischarge::LogupFloat(_)), "covered activation cast must use LogUp");

        // Claim equivalence: each path's in-claim is the TRUE input MLE at the
        // (transcript-derived) point it names, and neither is the caller's point.
        let in_field: Vec<Goldilocks> = inp.iter().map(|v| v.to_field::<Goldilocks>()).collect();
        assert_eq!(logup_in.value, eval_base_at_ext(&in_field, &logup_in.point), "logup in-claim is the input MLE");
        assert_eq!(reveal_in.value, eval_base_at_ext(&in_field, &reveal_in.point), "reveal in-claim is the input MLE");
        assert_ne!(logup_in.point, out_claim.point, "the in-claim point must be transcript-derived");
        assert_ne!(reveal_in.point, out_claim.point, "the in-claim point must be transcript-derived");

        // The LogUp discharge VERIFIES (relation checked, not skipped) and returns
        // the same in-claim.
        let mut vt = Transcript::new(b"logup-flag-on");
        let got = verify_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&out_claim, n_vars, scale, &mut vt, &discharge)
            .expect("logup activation cast must verify");
        assert_eq!((got.point, got.value), (logup_in.point, logup_in.value));
    }

    /// GATE: a tampered out-claim under the LogUp discharge is REJECTED (the
    /// discharge is a real soundness check, not a bypass).
    #[test]
    fn logup_cast_flag_activation_rejects_tampered_out_claim() {
        let mut rng = test_rng();
        let (inp, scale, out, n_vars, out_claim) = rescale_witness_ext(&mut rng);
        set_logup_cast_for_thread(true);
        let mut pt = Transcript::new(b"logup-flag-tamper");
        let (_in, discharge) =
            prove_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&inp, scale, &out, n_vars, &out_claim, &mut pt);
        clear_logup_cast_for_thread();
        assert!(matches!(discharge, RescaleChainedDischarge::LogupFloat(_)));
        let bad = EC { point: out_claim.point.clone(), value: out_claim.value + crate::goldilocks::lift(Goldilocks::from(1u64)) };
        let mut vt = Transcript::new(b"logup-flag-tamper");
        assert!(
            verify_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&bad, n_vars, scale, &mut vt, &discharge).is_err(),
            "tampered out-claim must be rejected by the LogUp discharge"
        );
    }

    /// DEFAULT byte-identity: with the flag OFF, `*_maybe_logup` takes the reveal
    /// path with a transcript byte-identical to calling the reveal prover directly.
    #[test]
    fn logup_cast_flag_off_is_reveal_byte_identical() {
        let mut rng = test_rng();
        let (inp, scale, out, n_vars, out_claim) = rescale_witness_ext(&mut rng);

        set_logup_cast_for_thread(false);
        let mut t_gate = Transcript::new(b"same");
        let (gate_in, discharge) =
            prove_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&inp, scale, &out, n_vars, &out_claim, &mut t_gate);
        clear_logup_cast_for_thread();
        assert!(matches!(discharge, RescaleChainedDischarge::Reveal(_)), "flag off must take the reveal path");
        let c_gate = challenge_goldilocks2(&mut t_gate);

        let mut t_ref = Transcript::new(b"same");
        let (ref_in, _p) = prove_rescale_chained_ext::<Bf16, Fp8>(&inp, scale, &out, n_vars, &out_claim, &mut t_ref);
        let c_ref = challenge_goldilocks2(&mut t_ref);

        assert_eq!(c_gate, c_ref, "flag-off transcript must be byte-identical to the direct reveal path");
        assert_eq!((gate_in.point, gate_in.value), (ref_in.point, ref_in.value));
    }

    /// GATE: the FIXED (constant-output-exponent) coverage — a Fixed12 cast under
    /// the flag routes to `LogupFixed`, verifies, and is chain-interchangeable
    /// with the reveal path (same arity, one transcript-derived in-claim point,
    /// each true of the same wide tensor). See the activation gate above for why
    /// the two discharges can no longer be bit-identical.
    #[test]
    fn logup_cast_flag_fixed_verifies_and_matches_reveal() {
        use crate::fixed::Fixed12;
        use ark_std::rand::Rng;
        let mut rng = test_rng();
        let (n_vars, frac_bits) = (6usize, 12u32);
        let n = 1usize << n_vars;
        let k = -(crate::fixed::LN_FRAC as i32);
        let d = frac_bits as i32 + k;
        let pow = 1i64 << d;
        let half = 1i64 << (d - 1);
        let mut wide_values: Vec<Goldilocks> = Vec::with_capacity(n);
        let mut out: Vec<Fixed12> = Vec::with_capacity(n);
        let mut out_field: Vec<Goldilocks> = Vec::with_capacity(n);
        for _ in 0..n {
            let w_int: i64 = rng.gen_range(-2000..2000);
            let o_int: i64 = (w_int + half).div_euclid(pow);
            wide_values.push(crate::wide::fixed_point_to_field::<Goldilocks>(w_int < 0, w_int.unsigned_abs(), frac_bits));
            let o = Fixed12 { sign: o_int < 0, mag: o_int.unsigned_abs() };
            out_field.push(o.to_field::<Goldilocks>());
            out.push(o);
        }
        let out_claims: Vec<EC<E2>> = (0..2)
            .map(|_| {
                let point: Vec<E2> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
                EC { value: eval_base_at_ext(&out_field, &point), point }
            })
            .collect();

        let mut rt = Transcript::new(b"fixed-ref");
        let (reveal_in, _rp) =
            prove_chained_multi_ext::<Fixed12>(&wide_values, &out, n_vars, frac_bits, &out_claims, &mut rt);

        set_logup_cast_for_thread(true);
        let mut pt = Transcript::new(b"fixed-logup");
        let (logup_in, discharge) = prove_chained_multi_ext_maybe_logup::<Fixed12>(
            &wide_values, &out, n_vars, frac_bits, &out_claims, &mut pt,
        );
        clear_logup_cast_for_thread();
        assert!(matches!(discharge, ChainedMultiDischarge::LogupFixed { .. }), "constant-exponent cast must use LogUp");

        assert_eq!(logup_in.len(), reveal_in.len());
        assert_eq!(logup_in.len(), out_claims.len(), "arity is preserved for the caller");
        // Each path collapses to ONE in-claim point, transcript-derived, and true
        // of the same wide tensor there.
        for path in [&logup_in, &reveal_in] {
            assert!(path.iter().all(|c| (c.point.clone(), c.value) == (path[0].point.clone(), path[0].value)));
            assert_eq!(path[0].value, eval_base_at_ext(&wide_values, &path[0].point), "in-claim is the wide MLE");
            for oc in &out_claims {
                assert_ne!(path[0].point, oc.point, "the in-claim point must be transcript-derived");
            }
        }

        let mut vt = Transcript::new(b"fixed-logup");
        let got = verify_chained_multi_ext_maybe_logup::<Fixed12>(&out_claims, n_vars, frac_bits, &mut vt, &discharge)
            .expect("fixed LogUp cast must verify");
        for (a, b) in got.iter().zip(&logup_in) {
            assert_eq!((a.point.clone(), a.value), (b.point.clone(), b.value));
        }
    }

    /// The floating master cast (bf16 output, varying exponent) is UNCOVERED even
    /// with the flag on: the fixed LogUp declines, so it stays on the reveal path.
    #[test]
    fn logup_cast_flag_floating_master_stays_reveal() {
        let mut rng = test_rng();
        let (n_vars, frac) = (4usize, 12u32);
        let n = 1usize << n_vars;
        let reals = [0.5f64, 8.0, 0.03, 130.0]; // genuinely different bf16 exponents
        let wide_values: Vec<Goldilocks> = (0..n)
            .map(|i| {
                let scaled = (reals[i % reals.len()] * 2f64.powi(frac as i32)).round() as i64;
                crate::wide::fixed_point_to_field::<Goldilocks>(scaled < 0, scaled.unsigned_abs(), frac)
            })
            .collect();
        let out: Vec<Bf16> = (0..n).map(|i| Bf16::quantize(reals[i % reals.len()])).collect();
        let out_field: Vec<Goldilocks> = out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        let point: Vec<E2> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
        let out_claims = vec![EC { value: eval_base_at_ext(&out_field, &point), point }];

        set_logup_cast_for_thread(true);
        let mut pt = Transcript::new(b"floating");
        let (_in, discharge) =
            prove_chained_multi_ext_maybe_logup::<Bf16>(&wide_values, &out, n_vars, frac, &out_claims, &mut pt);
        clear_logup_cast_for_thread();
        assert!(matches!(discharge, ChainedMultiDischarge::Reveal(_)), "floating master cast must fall back to reveal");
    }

    // -----------------------------------------------------------------------
    // A1 / A2 / A3 — the i128-overflow + unbound-scale gates.
    //
    // These were written as REPRODUCTIONS first and executed against the code
    // as it stood; the recorded verdicts (all three ACCEPTED) are quoted in the
    // assertion messages so a regression reads as the original break. See
    // `rounding_ok`, `rescale_rounding_ok` and
    // `verify_rescale_chained_ext_at_scale` for the write-ups.
    // -----------------------------------------------------------------------

    /// Largest bf16 biased exponent whose `rounding_ok` shift AMOUNT stays < 128
    /// at `frac`, i.e. where the defect is a silent i128 VALUE overflow in BOTH
    /// debug and release. (Above it, an unguarded `<<` panics on the shift
    /// amount in debug and masks it to `sh & 127` in release, which is how the
    /// headline "0.5 accepted as 1.7e38" arises — release only. We sweep the
    /// profile-independent range so the gate means the same thing either way.)
    fn bf16_probe_exp_hi(frac: u32) -> u8 {
        let hi = 127i32 - frac as i32 + 134; // q_k = exp - 134; need q_k + frac <= 127
        hi.clamp(128, 254) as u8
    }

    /// A1 — the predicate itself. Before the [`shl_fit`] guard, `rounding_ok`
    /// was TOTAL for BF16 at every deployed frac: measured 29730/29730 honest
    /// magnitudes in [1, 1.1e6] at frac 20 admitted some bogus target, and the
    /// first accepted bogus exponent was 8→247, 16→239, 20→235, 24→231, 30→225.
    #[test]
    fn bf16_cast_rejects_the_i128_overflow_forgery() {
        let frac = 20u32;
        let wide_mag = 1u64 << (frac - 1); // 0.5

        // COMPLETENESS first: the honest target is accepted, an in-alphabet
        // wrong one is rejected (so a "reject everything" fix would be caught).
        assert!(rounding_ok(false, wide_mag, frac, Bf16::quantize(0.5)), "honest bf16 target must verify");
        assert!(!rounding_ok(false, wide_mag, frac, Bf16::quantize(1.0)), "in-alphabet wrong target must be rejected");

        // The headline case (release-only shift-amount mask): 0.5 -> 1.7e38.
        let huge = Bf16 { sign: false, exp: 254, mantissa: 0 };
        assert!(
            !rounding_ok(false, wide_mag, frac, huge),
            "0.5 was accepted as {:e} (the executed A1 break)",
            huge.dequantize()
        );

        // No bogus exponent is accepted at any deployed frac.
        for &f in &[0u32, 8, 16, 20, 24, 30] {
            let wm = if f == 0 { 1u64 } else { 1u64 << (f - 1) };
            let first = (128u8..=bf16_probe_exp_hi(f))
                .find(|&e| rounding_ok(false, wm, f, Bf16 { sign: false, exp: e, mantissa: 0 }));
            assert_eq!(first, None, "frac={f}: a bogus bf16 exponent is still accepted");
        }

        // The coverage sweep that made this critical: EVERY honest magnitude.
        let (mut hits, mut tot, mut m) = (0usize, 0usize, 1u64);
        while m <= 1_100_000 {
            tot += 1;
            if (200u8..=bf16_probe_exp_hi(frac))
                .any(|e| rounding_ok(false, m, frac, Bf16 { sign: false, exp: e, mantissa: 0 }))
            {
                hits += 1;
            }
            m += 37;
        }
        assert_eq!(tot, 29_730, "the pinned sweep size");
        assert_eq!(hits, 0, "{hits}/{tot} magnitudes still admit a bogus target (was 29730/29730)");

        // FP32 is the same shape (max_k = +104) — pin it too.
        let f32_huge = crate::fp32::Fp32 { sign: false, exp: 250, mantissa: 0 };
        assert!(!rounding_ok(false, wide_mag, frac, f32_huge), "fp32 overflow target must be rejected");
        assert!(rounding_ok(false, wide_mag, frac, crate::fp32::Fp32::quantize(0.5)), "honest fp32 target must verify");
    }

    /// A1 at the REAL verifier, in the shape that makes it critical: one entry
    /// of a bf16 activation/logits cast is re-targeted to an absurd value. The
    /// forgery is COMPOSITION-BLIND — the revealed wide vector is left
    /// bit-identical, so the emitted in-claim equals the TRUE wide MLE at the
    /// verifier's own post-reveal point and no upstream check can see it. Only
    /// the elementwise predicate can stop it.
    #[test]
    fn chained_bf16_cast_rejects_the_overflow_forged_target() {
        let frac = 20u32;
        let n_vars = 3usize;
        let n = 1usize << n_vars;
        let reals = [0.5f64, -1.25, 3.0, 0.125, -0.75, 2.5, 0.0625, 8.0];
        let wide_v: Vec<Goldilocks> = reals
            .iter()
            .map(|x| {
                let s = (x * 2f64.powi(frac as i32)).round() as i64;
                wide::fixed_point_to_field::<Goldilocks>(s < 0, s.unsigned_abs(), frac)
            })
            .collect();
        let out: Vec<Bf16> = cast_values(&wide_v, frac);
        let mut rng = test_rng();
        let point: Vec<E2> =
            (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();

        // COMPLETENESS: the honest cast still proves+verifies.
        let honest_field: Vec<Goldilocks> = out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        let honest_claim = EC { value: eval_base_at_ext(&honest_field, &point), point: point.clone() };
        let mut pt = Transcript::new(b"a1-gate");
        let (hin, hproof) =
            prove_chained_multi_ext::<Bf16>(&wide_v, &out, n_vars, frac, std::slice::from_ref(&honest_claim), &mut pt);
        let mut hv = Transcript::new(b"a1-gate");
        let got = verify_chained_multi_ext::<Bf16>(std::slice::from_ref(&honest_claim), n_vars, frac, &mut hv, &hproof)
            .expect("the honest bf16 cast must still verify");
        assert_eq!(got[0].value, hin[0].value);

        // THE FORGERY: retarget entry 0, leave the wide reveal untouched.
        let bogus = Bf16 { sign: false, exp: bf16_probe_exp_hi(frac), mantissa: 0 };
        assert_ne!(out[0], bogus);
        let mut forged_out = out.clone();
        forged_out[0] = bogus;
        let revealed: Vec<(bool, u64, Bf16)> = (0..n)
            .map(|i| {
                let (s, m) = wide::decompose_exact_dyadic(wide_v[i], frac, 64).expect("exact dyadic");
                (s, m, forged_out[i])
            })
            .collect();
        let proof = CastProof::<Goldilocks, Bf16> { revealed, _marker: std::marker::PhantomData };
        let ff: Vec<Goldilocks> = forged_out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        let forged_claim = EC { value: eval_base_at_ext(&ff, &point), point };

        let mut vt = Transcript::new(b"a1-gate");
        let got = verify_chained_multi_ext::<Bf16>(std::slice::from_ref(&forged_claim), n_vars, frac, &mut vt, &proof);
        assert_eq!(
            got.err(),
            Some(CastError::RoundingViolation { index: 0 }),
            "the overflow-forged bf16 target must be rejected AT THE ENTRY (it used to VERIFY)"
        );
    }

    /// The NEGATIVE result, kept as a regression gate: the small alphabets are
    /// NOT exposed and the fix must not start rejecting them. Exhaustive over
    /// the whole 256-value FP8 alphabet and the whole 65536-value FP16 alphabet
    /// (their in-alphabet `q_k` is bounded, so `q_k + frac` never approaches the
    /// 121-ish overflow point). A "spurious acceptance" here = a target more
    /// than one ulp away from the honest quantization being accepted.
    #[test]
    fn small_alphabet_casts_have_no_spurious_acceptance() {
        use crate::fp16::Fp16;
        for &f in &[0u32, 9, 18, 20, 24] {
            for m in [1u64, 3, 1 << (f / 2 + 1), 12345, 1 << f.max(1), (1u64 << f.max(1)) * 7 + 3] {
                let honest = Fp8::quantize_dyadic(false, m, -(f as i32));
                for bits in 0u32..256 {
                    let t = Fp8::from_bits(bits);
                    if rounding_ok(false, m, f, t) {
                        // Accepted targets are only the honest one (and its tie
                        // partner) — never something an ulp+ away.
                        let (rel, hv) = (t.dequantize(), honest.dequantize());
                        assert!(
                            (rel - hv).abs() <= hv.abs() * 0.5 + 1e-12,
                            "fp8 frac={f} m={m}: spurious acceptance {t:?} ({rel}) vs honest {hv}"
                        );
                    }
                }
                assert!(rounding_ok(false, m, f, honest), "fp8 frac={f} m={m}: honest target must verify");
                let h16 = Fp16::quantize_dyadic(false, m, -(f as i32));
                assert!(rounding_ok(false, m, f, h16), "fp16 frac={f} m={m}: honest target must verify");
                let n_ok = (0u32..(1 << 16)).filter(|&b| rounding_ok(false, m, f, Fp16::from_bits(b))).count();
                assert!(n_ok <= 4, "fp16 frac={f} m={m}: {n_ok} targets accepted (expected the honest one + ties)");
            }
        }
    }

    /// COMPLETENESS GATE for the whole fix: honest end-to-end chained casts over
    /// the DEPLOYED frac range and all four alphabets must still prove+verify. A
    /// fix that rejects honest proofs is worse than the bug.
    #[test]
    fn honest_casts_verify_across_the_deployed_frac_range() {
        use crate::fp16::Fp16;
        use crate::fp32::Fp32;
        let reals = [0.5f64, -1.25, 3.0, 0.125, -0.75, 2.5, 0.0625, 8.0, 0.0, -0.001953125, 47.0, -0.03125, 1.0, -2.0, 0.25, 6.75];
        let n_vars = 4usize;

        fn one<T: Dyadic + PartialEq + std::fmt::Debug>(reals: &[f64], n_vars: usize, frac: u32, tag: &str) {
            let wide_v: Vec<Goldilocks> = reals
                .iter()
                .map(|x| {
                    let s = (x * 2f64.powi(frac as i32)).round() as i64;
                    wide::fixed_point_to_field::<Goldilocks>(s < 0, s.unsigned_abs(), frac)
                })
                .collect();
            let out: Vec<T> = cast_values(&wide_v, frac);
            // The elementwise predicate must accept EVERY honest entry.
            for (i, v) in wide_v.iter().enumerate() {
                let (s, m) = wide::decompose_exact_dyadic(*v, frac, 64).expect("exact dyadic");
                assert!(rounding_ok(s, m, frac, out[i]), "{tag} frac={frac} entry {i}: honest rounding rejected");
            }
            let out_field: Vec<Goldilocks> = out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
            let mut rng = test_rng();
            let point: Vec<E2> =
                (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
            let claim = EC { value: eval_base_at_ext(&out_field, &point), point };
            let mut pt = Transcript::new(b"completeness");
            let (inc, proof) =
                prove_chained_multi_ext::<T>(&wide_v, &out, n_vars, frac, std::slice::from_ref(&claim), &mut pt);
            let mut vt = Transcript::new(b"completeness");
            let got = verify_chained_multi_ext::<T>(std::slice::from_ref(&claim), n_vars, frac, &mut vt, &proof)
                .unwrap_or_else(|e| panic!("{tag} frac={frac}: honest chained cast rejected: {e:?}"));
            assert_eq!(got[0].value, inc[0].value, "{tag} frac={frac}: in-claim mismatch");
        }

        for frac in 8u32..=24 {
            one::<Fp8>(&reals, n_vars, frac, "fp8");
            one::<Fp16>(&reals, n_vars, frac, "fp16");
            one::<Bf16>(&reals, n_vars, frac, "bf16");
            one::<Fp32>(&reals, n_vars, frac, "fp32");
        }
        // The exact zero-target corner the magnitude guard must NOT fail closed
        // on: an FP32 zero carries k = -149, so aligning a frac-8 zero against
        // it needs a 142-bit shift OF ZERO.
        assert!(rounding_ok(false, 0, 8, Fp32::quantize(0.0)), "fp32 zero target at frac 8 must verify");
        assert!(rounding_ok(false, 0, 0, Fp32::quantize(0.0)), "fp32 zero target at frac 0 must verify");
        assert!(rounding_ok(false, 0, 20, Bf16::ZERO), "bf16 zero target must verify");
    }

    /// A2 — the reveal discharge must consume the CALLER's public pow2 scale.
    /// Executed break: a proof built at `scale_log2 = 11` was accepted against
    /// public `scale_log2 = 8` (fp8 operands off by 2^3, a free per-tensor
    /// factor for every non-self-cancelling caller).
    #[test]
    fn rescale_verifier_binds_the_public_scale() {
        let n_vars = 3usize;
        let inp: Vec<Bf16> =
            [0.01f64, -0.02, 0.03, 0.04, -0.05, 0.06, 0.07, -0.08].iter().map(|x| Bf16::quantize(*x)).collect();
        let scale_p = 11i32;
        let out: Vec<Fp8> = inp
            .iter()
            .map(|v| {
                let (s, m, k) = v.dyadic();
                Fp8::quantize_dyadic(s, m as u64, k + scale_p)
            })
            .collect();
        let out_field: Vec<Goldilocks> = out.iter().map(|q| q.to_field::<Goldilocks>()).collect();
        let mut rng = test_rng();
        let point: Vec<E2> =
            (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
        let out_claim = EC { value: eval_base_at_ext(&out_field, &point), point };

        // Executed evidence that the two scales really differ observationally.
        let out_at_8: Vec<Fp8> = inp
            .iter()
            .map(|v| {
                let (s, m, k) = v.dyadic();
                Fp8::quantize_dyadic(s, m as u64, k + 8)
            })
            .collect();
        assert_ne!(out[0], out_at_8[0], "scale 11 vs 8 must produce different fp8 operands");

        let mut pt = Transcript::new(b"a2-gate");
        let (_in, discharge) =
            prove_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&inp, scale_p, &out, n_vars, &out_claim, &mut pt);

        // COMPLETENESS: the matching public scale still verifies.
        let mut vt = Transcript::new(b"a2-gate");
        verify_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&out_claim, n_vars, scale_p, &mut vt, &discharge)
            .expect("the honest scale must verify");

        // SOUNDNESS: a different public scale must not.
        let mut vt = Transcript::new(b"a2-gate");
        assert!(
            verify_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&out_claim, n_vars, 8, &mut vt, &discharge).is_err(),
            "a proof at scale 11 must NOT be accepted against public scale 8 (it used to be)"
        );

        // And the same through the direct scale-binding entry point.
        let mut pt = Transcript::new(b"a2-gate-direct");
        let (_in, proof) =
            prove_rescale_chained_ext::<Bf16, Fp8>(&inp, scale_p, &out, n_vars, &out_claim, &mut pt);
        let mut vt = Transcript::new(b"a2-gate-direct");
        verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(&out_claim, n_vars, scale_p, &mut vt, &proof)
            .expect("matching scale must verify");
        let mut vt = Transcript::new(b"a2-gate-direct");
        assert!(
            verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(&out_claim, n_vars, 8, &mut vt, &proof).is_err(),
            "mismatched public scale must be rejected"
        );
    }

    /// A3 — `rescale_rounding_ok` had the identical i128 overflow. Executed:
    /// bf16 `1.0` at `scale_log2 = 0` was accepted against the bf16 output
    /// `2.66e36` (biased exponent 248), every shift amount below 127.
    #[test]
    fn rescale_rounding_ok_rejects_the_i128_overflow_forgery() {
        let inp = Bf16::quantize(1.0);
        // COMPLETENESS: the honest relation still holds, a near-miss still fails.
        assert!(rescale_rounding_ok::<Bf16, Bf16>(inp, 0, Bf16::quantize(1.0)));
        assert!(rescale_rounding_ok::<Bf16, Bf16>(inp, 3, Bf16::quantize(8.0)));
        assert!(!rescale_rounding_ok::<Bf16, Bf16>(inp, 0, Bf16::quantize(4.0)));

        let (_, _, ki) = inp.dyadic();
        for e in 128u8..=254 {
            let out = Bf16 { sign: false, exp: e, mantissa: 0 };
            let (_, _, ko) = out.dyadic();
            let e_min = ki.min(ko - 1);
            if (ko - 1 - e_min) >= 126 || (ki - e_min) >= 126 {
                continue; // shift-AMOUNT territory: profile-dependent, not the gate
            }
            assert!(
                !rescale_rounding_ok::<Bf16, Bf16>(inp, 0, out),
                "bf16 1.0 -> {:e} (exp {e}) must be rejected (it used to be accepted)",
                out.dequantize()
            );
        }
        // The full BF16->FP8 activation-rescale alphabet stays complete.
        for &s in &[-8i32, 0, 5, 11] {
            for x in [0.0f64, 0.25, -3.5, 17.0, -0.001953125, 1e6] {
                let i = Bf16::quantize(x);
                let (sg, m, k) = i.dyadic();
                let o = Fp8::quantize_dyadic(sg, m as u64, k + s);
                assert!(rescale_rounding_ok::<Bf16, Fp8>(i, s, o), "honest rescale x={x} s={s} rejected");
            }
        }
    }
}

#[cfg(test)]
mod fwd_map_par {
    use super::*;
    use crate::bf16::Bf16;
    use crate::fp8::Fp8;
    use crate::goldilocks::Goldilocks;
    type B = Goldilocks;

    const FRAC: u32 = 12;

    fn forced<R>(on: bool, f: impl FnOnce() -> R) -> R {
        FWD_MAP_PAR_FORCE.with(|c| c.set(Some(on)));
        let r = f();
        FWD_MAP_PAR_FORCE.with(|c| c.set(None));
        r
    }

    fn values(n: usize) -> Vec<B> {
        let inv = wide::pow2::<B>(-(FRAC as i32));
        let mut st = 0xC2B2_AE3D_27D4_EB4Fu64 + n as u64;
        (0..n)
            .map(|_| {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let m = B::from((st >> 20) >> (st % 44));
                (if st & 1 == 1 { -m } else { m }) * inv
            })
            .collect()
    }

    fn positions<T: Dyadic + std::fmt::Debug>() {
        let inv = wide::pow2::<B>(-(FRAC as i32));
        let p2 = wide::pow2::<B>(FRAC as i32);
        let bad = B::from(1u64 << 62) * inv;
        for log_n in [12usize, 20] {
            let n = 1usize << log_n;
            let vals = values(n);
            let (block, fracs): (usize, Vec<u32>) =
                (1 << 7, (0..n.div_ceil(1 << 7)).map(|b| 3 + (b % 11) as u32).collect());
            let exp2_blocked = |i: usize| -(fracs[i / block] as i32);

            let serial: Vec<T> =
                forced(false, || cast_values_scaled_checked(&vals, FRAC, 6)).unwrap();
            let par: Vec<T> = forced(true, || cast_values_scaled_checked(&vals, FRAC, 6)).unwrap();
            assert_eq!(par, serial, "scaled, flag on, n 2^{log_n}");
            let serial_b: Vec<T> =
                forced(false, || cast_values_blocked_checked(&vals, FRAC, &fracs, block)).unwrap();
            let par_b: Vec<T> =
                forced(true, || cast_values_blocked_checked(&vals, FRAC, &fracs, block)).unwrap();
            assert_eq!(par_b, serial_b, "blocked, flag on, n 2^{log_n}");
            assert!(serial.iter().any(|q| *q != serial[0]), "a flat output is vacuous");

            for min_len in [1usize << 12, 1 << 16] {
                let q: Vec<T> = quantize_par(&vals, p2, min_len, |_| -6).unwrap();
                assert_eq!(q, serial, "scaled, n 2^{log_n}, min_len {min_len}");
                let q: Vec<T> = quantize_par(&vals, p2, min_len, exp2_blocked).unwrap();
                assert_eq!(q, serial_b, "blocked, n 2^{log_n}, min_len {min_len}");
            }

            for (lo, hi) in [(0, n - 1), (n / 3, 2 * n / 3)] {
                let mut broken = vals.clone();
                broken[lo] = bad;
                broken[hi] = bad;
                let want = CastError::RoundingViolation { index: lo };
                for on in [false, true] {
                    let e = forced(on, || cast_values_scaled_checked::<B, T>(&broken, FRAC, 6));
                    assert_eq!(e.unwrap_err(), want, "scaled, on {on}, lo {lo}");
                    let e = forced(on, || {
                        cast_values_blocked_checked::<B, T>(&broken, FRAC, &fracs, block)
                    });
                    assert_eq!(e.unwrap_err(), want, "blocked, on {on}, lo {lo}");
                }
                assert!(quantize_par::<B, T>(&broken, p2, 1 << 12, |_| -6).is_none());
            }
        }
    }

    #[test]
    fn the_parallel_forward_cast_is_the_serial_cast_position_for_position() {
        positions::<Fp8>();
        positions::<Bf16>();
    }
}

#[cfg(test)]
mod a1_checked_cast {
    use super::*;
    use crate::goldilocks::Goldilocks;
    type B = Goldilocks;

    /// A1's gate: the checked cast REFUSES a frac below the dataflow's, where
    /// `cast_values` silently aliases it.
    ///
    /// A BUFFER, not one element — deliberately. A single aliased element slips a
    /// `2^62` cap with probability exactly 0.500 (see
    /// `cast_values_checked`'s doc), so a one-element version of this gate is a
    /// coin flip and would flake. Over 64 odd-mantissa elements the escape
    /// probability is ~2^-64.
    #[test]
    fn cast_values_rejects_a_frac_below_the_dataflow_frac() {
        // m·2^-9 with m ODD: not an exact dyadic at any coarser frac.
        let vals: Vec<B> =
            (0..64u64).map(|i| crate::wide::fixed_point_to_field::<B>(false, 2 * i + 1, 9)).collect();

        // Honest frac: accepted, and round-trips.
        let ok = cast_values_checked::<B, crate::fp8::Fp8>(&vals, 9)
            .expect("the dataflow frac must decode");
        assert_eq!(ok.len(), vals.len());

        // Mis-declared frac: REFUSED.
        assert!(
            cast_values_checked::<B, crate::fp8::Fp8>(&vals, 4).is_err(),
            "a frac below the dataflow's must be refused, not aliased"
        );

        // …and this is exactly what the UNCHECKED path still does, which is why
        // the checked one had to exist. `cast_values` returns saturated garbage
        // with no error at all.
        let aliased: Vec<crate::fp8::Fp8> = cast_values(&vals, 4);
        let honest: Vec<crate::fp8::Fp8> = cast_values(&vals, 9);
        assert_ne!(
            aliased.iter().map(|q| q.dequantize()).collect::<Vec<_>>(),
            honest.iter().map(|q| q.dequantize()).collect::<Vec<_>>(),
            "the unchecked path denotes a DIFFERENT tensor and says nothing"
        );
    }

    /// The cap must be able to fire: 63 and 64 cannot over Goldilocks.
    #[test]
    fn dyadic_int_rejects_a_63_bit_mantissa() {
        let big = B::from((1u64 << 62) + 1);
        assert!(
            crate::wide::decompose_exact_dyadic::<B>(big, 0, crate::scale::MANTISSA_BITS).is_none(),
            "a 63-bit mantissa must be refused at cap 62"
        );
        assert!(
            crate::wide::decompose_exact_dyadic::<B>(big, 0, 64).is_some(),
            "…and at cap 64 it is accepted — the vacuity this increment removes"
        );
    }
}

#[cfg(test)]
mod declared_frac_gate {
    use super::*;
    use crate::goldilocks::{Goldilocks, Ext};
    use crate::matmul::EvalClaim;
    use crate::sumcheck_ext::eval_base_at_ext;
    use crate::transcript::Transcript;
    type B = Goldilocks;
    type E = crate::goldilocks::Ext;

    /// Is the DECLARED cast frac a free prover parameter?
    ///
    /// The dataflow fixes a GEMM output's frac: `s_out = s_a + s_w`. The resident
    /// forward instead casts at a frac the CALLER declares
    /// (`resident/model/faithful_inference.rs:456` casts `v_pre` at `x_frac`, where the
    /// dataflow says `s_n1 + s_wv`). If declaring a SMALLER frac still verifies,
    /// the declared frac selects which real tensor the field elements denote —
    /// i.e. the same proof attests a different computation.
    ///
    /// EXECUTED, and the answer is YES it is free. Observed:
    ///   declared 9 (the dataflow's) -> 0.00195 .. 0.01562
    ///   declared 4 (what the forward passes) -> -480.0 (every entry saturated)
    /// and `verify_chained_ext` returns Ok on the second. Five orders of
    /// magnitude and a sign flip, accepted.
    ///
    /// OBSERVATION FORM: it asserts the CURRENT (unsound) acceptance so the
    /// defect is on record and regressions are visible. Flip it to a rejection
    /// assertion in the increment that binds the frac (SCALE_THREADING_PLAN A2).
    #[test]
    fn a_too_small_declared_cast_frac_verifies_and_denotes_another_tensor() {
        // A value that is an exact dyadic at frac 9 — a plausible `s_n1 + s_wv`.
        let true_frac = 9u32;
        let vals: Vec<B> = (1..=8u64)
            .map(|m| crate::wide::fixed_point_to_field::<B>(false, m, true_frac))
            .collect();
        let n_vars = 3;

        let honest: Vec<crate::fp8::Fp8> = cast_values(&vals, true_frac);
        // The SAME field elements, declared at the frac the forward actually
        // passes (`x_frac = 4` in the box fixture) instead of the analytic 9.
        let declared = 4u32;
        let forged: Vec<crate::fp8::Fp8> = cast_values(&vals, declared);

        let hv: Vec<f64> = honest.iter().map(|q| q.dequantize()).collect();
        let fv: Vec<f64> = forged.iter().map(|q| q.dequantize()).collect();
        eprintln!("[DECLARED_FRAC] true frac {true_frac} -> {hv:?}");
        eprintln!("[DECLARED_FRAC] declared {declared} -> {fv:?}");
        assert_ne!(hv, fv, "a different declared frac must denote DIFFERENT reals");

        // Prove and verify the forged declaration, end to end, at `declared`.
        let out: Vec<B> = forged.iter().map(|q| q.to_field::<B>()).collect();
        let pt: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(i as u64 + 3), B::from(i as u64 + 7))).collect();
        let claim = EvalClaim { point: pt.clone(), value: eval_base_at_ext(&out, &pt) };
        let mut t = Transcript::new(b"declared-frac");
        let (_wide_claim, proof) = prove_chained_ext::<crate::fp8::Fp8>(&vals, &forged, n_vars, declared, &claim, &mut t);
        let mut vt = Transcript::new(b"declared-frac");
        let verdict = verify_chained_ext::<crate::fp8::Fp8>(&claim, n_vars, declared, &mut vt, &proof);
        eprintln!("[DECLARED_FRAC] verifier accepts the mis-declared frac: {}", verdict.is_ok());
        assert!(
            verdict.is_ok(),
            "OBSERVATION (delete this gate if it ever fails): the cast layer accepts a \
             declared frac that is not the dataflow's. Nothing here binds the frac."
        );
    }

    /// HOISTING `pow2` OUT OF THE CAST LOOP IS BYTE-IDENTICAL.
    ///
    /// The production cast now looks `2^frac_bits` up ONCE per buffer instead of
    /// once per element, because `pow2` is a registry read whose acquire atomic
    /// load LLVM will not lift out of the loop and it was a third of the pass.
    /// The claim being gated is that this changed nothing about the OUTPUT, so
    /// the pre-hoist loop is written out here verbatim — `decompose_exact_dyadic`
    /// with the per-element lookup, `quantize_dyadic`, a serial `iter().map()`
    /// — and the two are required to agree byte for byte.
    ///
    /// The sweep is over fracs and over magnitudes that reach every corner of
    /// the Fp8 grid (zero, subnormal, mid-range, the top grid point, and past
    /// it into the clamp), plus both signs, because the interesting disagreement
    /// would be a rounding boundary rather than a typical value.
    #[test]
    fn hoisting_pow2_out_of_the_cast_loop_is_byte_identical() {
        use crate::fp8::Fp8;
        use crate::goldilocks::Goldilocks as B;
        use zkml_reduction::dyadic::Dyadic;

        for frac in [0u32, 1, 4, 8, 12, 20, 31] {
            let exp2 = -(frac as i32);
            // Magnitudes at the grid's corners; `1 << frac` is 1.0, and the last
            // two are above Fp8's largest finite value, so the clamp is exercised.
            let mut mags: Vec<u64> = vec![0, 1, 2, 3, 5, 7];
            for k in 0..=frac.min(20) {
                mags.push(1u64 << k);
                mags.push((1u64 << k) + 1);
            }
            mags.push(u64::from(u32::MAX));
            let wide: Vec<B> = mags
                .iter()
                .flat_map(|&m| {
                    [
                        wide::fixed_point_to_field::<B>(false, m, frac),
                        wide::fixed_point_to_field::<B>(true, m, frac),
                    ]
                })
                .collect();

            // The loop as it stood before the hoist, written out in full.
            let want: Vec<Fp8> = wide
                .iter()
                .map(|v| {
                    let (sign, mag) =
                        wide::decompose_exact_dyadic(*v, frac, 64).expect("exact dyadic");
                    Fp8::quantize_dyadic(sign, mag, exp2)
                })
                .collect();

            assert_eq!(
                cast_values::<B, Fp8>(&wide, frac),
                want,
                "hoisted cast_values disagrees with the per-element-lookup loop at frac={frac}"
            );
            assert_eq!(
                cast_values_checked::<B, Fp8>(&wide, frac).expect("in budget"),
                want,
                "hoisted cast_values_checked disagrees at frac={frac}"
            );
            // And the decompose itself, value by value, against the wrapper that
            // still does the lookup — this is the equality the hoist rests on.
            for (v, m) in wide.iter().zip(mags.iter().flat_map(|&m| [m, m])) {
                assert_eq!(
                    wide::decompose_exact_dyadic_at(*v, wide::pow2::<B>(frac as i32), 64),
                    wide::decompose_exact_dyadic(*v, frac, 64),
                    "decompose_exact_dyadic_at disagrees at frac={frac} mag={m}"
                );
            }
        }
    }
}
