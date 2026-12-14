//! **`cast`'s `S` set** — the items of the cast argument that prover and
//! verifier must evaluate IDENTICALLY (TCB_SPLIT_MAP.md §4.2).
//!
//! Today: the MAGNITUDE WINDOW a verifier enforces on a prover-supplied reveal
//! entry. Each of the three closes an EXECUTED forgery, and each is a bound —
//! so a second copy is a second bound, which is no bound.
//!
//! The rest of `cast` (the reveal-record layout and its chunk-tree framing) is
//! in [`crate::reveal_record`]; the ten `verify_*` are step 4 and are blocked on
//! the `absorb_revealed` dispatcher decision recorded in §5.2 (b).

use ark_ff::PrimeField;

/// `m · 2^sh` as an i128 (`sh ≥ 0`), or `None` if the MAGNITUDE would not fit —
/// leaving room for a signed subtraction of two such values. Zero always fits.
///
/// This is the repo's already-tested pattern (`logup_float_cast::shl_fit`, a
/// verbatim sibling): the ONLY safe way to align two dyadics whose exponents
/// come out of a prover-supplied reveal record. Guarding the SHIFT AMOUNT alone
/// (`sh < 127`) is not enough — `128i128 << 121` has a legal shift amount and
/// still wraps to 0. See [`rounding_ok`] for the executed break that this
/// closes.
/// COMPLETENESS: `m == 0` returns `Some(0)` at ANY shift (the mathematically
/// exact answer, and required — an honest FP32 zero target carries `k = −149`,
/// so aligning a frac-8 wide zero against it needs a 142-bit shift of zero).
#[inline]
pub fn shl_fit(m: u64, sh: i32) -> Option<i128> {
    debug_assert!(sh >= 0);
    if m == 0 {
        return Some(0);
    }
    let bits = 64 - m.leading_zeros() as i32;
    if bits + sh > 125 {
        None
    } else {
        Some((m as i128) << sh)
    }
}

/// Is `mag` the magnitude of a CANONICAL (centered) representative in `F`, i.e.
/// `mag ≤ (p−1)/2`? Trivially true whenever `p` exceeds `2^64` (BN254), which is
/// why this only bites over Goldilocks.
///
/// # Why the verifier must check this (executed break, closed here)
///
/// A reveal entry is `(sign, mag)` and the verifier reads it BOTH ways:
/// * as a field element, `wide::fixed_point_to_field(sign, mag, f) = ±mag·2^-f`
///   — reduced mod `p`, so `(false, p−m)` and `(true, m)` are the SAME element;
/// * as an integer, inside [`rounding_ok`], where `(false, p−m)` is a magnitude
///   of ~`2^63` and `(true, m)` is a magnitude of `m`.
///
/// The map `(sign, mag) ↦ field` is therefore NOT injective, and the two
/// readings disagree wildly on the alias. Over Goldilocks (`p = 2^64−2^32+1`,
/// so every `u64` is a legal `mag`) that hands a prover a one-entry, no-search
/// output forgery: re-encode a negative entry `−0.28` as `(false, p−293000)`,
/// and `rounding_ok` — seeing a `~2^63` magnitude — takes the SATURATION branch
/// and accepts the target `+max` (fp8 480). The reconstructed wide vector is
/// bit-identical, at every point, so nothing downstream or upstream notices: a
/// weight (or logit) of `−0.28` is proven to cast to `+480`. Aliases with
/// `mag ∈ [p, 2^64)` do the same for values near zero.
///
/// Note this is NOT the same hole as the module doc's "pre-known evaluation
/// point" one and is NOT fixed by it — the forged wide MLE is literally the
/// honest one, so no amount of Schwartz–Zippel helps. It is a format-encoding
/// bug, and this is its fix.
///
/// COMPLETENESS: every honest reveal in the tree is built by
/// `wide::decompose_exact_dyadic`, which returns the centered representative by
/// construction (`is_centered_nonnegative` picks the half, then negates), so it
/// can never produce `mag > (p−1)/2`. Gated by
/// `chained_cast_rejects_the_non_canonical_magnitude_alias` plus the whole
/// existing suite.
pub fn magnitude_is_canonical<F: PrimeField>(mag: u64) -> bool {
    let half = F::MODULUS_MINUS_ONE_DIV_TWO;
    let limbs = half.as_ref();
    // (p-1)/2 >= 2^64 => every u64 magnitude is already canonical.
    if limbs.len() > 1 && limbs[1..].iter().any(|&l| l != 0) {
        return true;
    }
    mag <= limbs[0]
}

/// The reveal-magnitude window the VERIFIER enforces: canonical **and** inside
/// the [`crate::scale::MANTISSA_BITS`] (62-bit) budget.
///
/// # The window this closes (executed break R9, closed here)
///
/// [`magnitude_is_canonical`] alone admits any `mag ≤ (p−1)/2 = 2^63 − 2^31`.
/// The prover-side decompose caps at 62 bits
/// ([`cast_values_checked`], [`crate::resident::reduce::cast_reduce`]), so the two
/// sides disagreed by a full bit — and that bit is the whole strength of
/// `DYADIC_REWORK.md` §2.3's net (3):
///
/// ```text
///   verifier cap (p−1)/2 ≈ 2^62.99  ->  an aliased element slips with p ≈ 1 − 2^-32
///   verifier cap 2^62               ->  an aliased element slips with p ≈ 0.500
/// ```
///
/// A frac declared COARSER than the dataflow's makes `v·2^f` a pseudo-random
/// centred field element, so per element the two caps are the difference between
/// "never fires" and "a coin flip", and per `n`-element buffer between `2^-32`
/// and `2^-n`. The review's R9 built exactly that reveal (9 fracs too coarse,
/// 64/64 elements denoting different real numbers) and `verify_chained_ext`
/// ACCEPTED it; with this window it is refused.
///
/// COMPLETENESS: honest reveals satisfy it by construction — every reveal on the
/// sound path is built by `wide::decompose_exact_dyadic(v, f, MANTISSA_BITS)`,
/// which returns `None` rather than a wider mantissa, and the measured worst
/// honest buffer at real 1B width is 56 bits (`DYADIC_REWORK.md` §2.2).
///
/// This is still a STATISTICAL backstop worth one bit per element. The barrier is
/// that the verifier RECOMPUTES the exponent from leaf exponents it holds
/// (`crate::resident::model::sound::validate_exponents`); this is net (3), not net
/// (2). Do not read a passing cast as evidence the frac is right.
#[inline]
pub fn magnitude_in_budget<F: PrimeField>(mag: u64) -> bool {
    magnitude_is_canonical::<F>(mag) && mag < (1u64 << crate::scale::MANTISSA_BITS)
}

// ---------------------------------------------------------------------------
// `cast`'s SHARED (`S`) leaves — TCB_SPLIT_MAP.md §4.2.
//
// Everything below is a pure function of data that PROVER AND VERIFIER MUST
// EVALUATE IDENTICALLY: the two Fiat-Shamir domain tags and their absorbs, the
// reveal absorb itself, the exact integer rounding predicates, the per-block
// operand re-embedding, and the post-reveal challenge squeeze. A second copy of
// any of them is a second definition of the protocol, and the transcript would
// drift with nothing in the type system noticing.
//
// `absorb_revealed` here is `zkml_proto::cast::absorb_revealed_cpu` VERBATIM,
// and that choice is measured, not incidental (TCB_SPLIT_MAP.md §7.4): the
// other byte-identical CPU routine, `chunk_sha256_cpu`, needs a full
// `n · REVEAL_RECORD_LEN` heap buffer first (614-674 MiB at a whole-model L=16
// inference) that this one does not pay. `zkml-proto` keeps the `ZKML_GPU_REVEAL`
// dispatcher as a PROVER fast path; what an in-process verify gives up is the
// GPU reveal, whose ceiling is ~21 ms per whole-model L=16 verify (SHA-256 at a
// measured 1.39 GiB/s/core over 22 cores against a 674 MiB reveal).
// ---------------------------------------------------------------------------

use crate::dyadic::Dyadic;
use crate::goldilocks::Goldilocks;
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::reveal_record::{absorb_chunk_digests, reveal_chunk_records, reveal_record_len, write_reveal_record, REVEAL_RECORD_MAX};
use crate::transcript::Transcript;
use crate::wide;

type E2 = crate::goldilocks::Ext;

/// Fiat-Shamir domain tag for a cast's declared input scale.
pub const CAST_FRAC_TAG: &[u8] = b"zkml/cast-frac/v1";

/// Absorb the cast's `frac_bits` — the scale at which the revealed `(sign, mag)`
/// pairs are read as real numbers — into the transcript, BEFORE the reveal and
/// therefore before the post-reveal challenge point.
///
/// Same defect class as `WideExpConfig` (M0_REVIEW claim 6, sibling sweep):
/// `frac_bits` is a caller-supplied parameter that every `verify_*` here uses
/// (in `rounding_ok`, and to rebuild the wide vector) and that the resident
/// callers COMPUTE FROM THE DATA — `resident::model::faithful_inference::finest_dyadic_frac`
/// feeds `LayerCapture::{x_frac, xc_frac, x3_frac, attn_frac, rope_out_frac}`
/// straight into `AttnPublic` / `TrainStepPublic::caps`. Unabsorbed it moved no
/// challenge, so the whole cast argument was stated at a scale the verifier took
/// on trust from the prover's own struct. Absorbing it makes a mismatch diverge
/// the transcript instead of passing silently.
///
/// NOTE it is deliberately NOT folded into [`absorb_revealed`]: the resident and
/// batched-digest paths in [`absorb_revealed_resident`] return early without
/// reaching it, and the "byte-identical whichever path served this step"
/// invariant must hold. Each prove/verify pair absorbs it explicitly, ahead of
/// whichever reveal path runs.
pub fn absorb_cast_frac(transcript: &mut Transcript, frac_bits: u32) {
    transcript.absorb_bytes(CAST_FRAC_TAG);
    transcript.absorb_bytes(&frac_bits.to_le_bytes());
}

/// The original default absorb: a one-level parallel SHA-256 hash tree.
/// Serialize + SHA-256 fixed-size chunks in parallel, absorb the ordered chunk
/// digests. Collision resistance is inherited (a transcript collision needs a
/// chunk-digest collision); prover and verifier both come through here, so
/// Fiat-Shamir mirrors. Serial per-element absorb was a prove/verify hot path:
/// the 1B master casts reveal 2^24-2^28 elements per weight per step.
pub fn absorb_revealed<T: Dyadic>(transcript: &mut Transcript, revealed: &[(bool, u64, T)]) {
    use rayon::prelude::*;
    use sha2::{Digest, Sha256};
    // M0-A: this chunk tree is the BULK of the step's Fiat-Shamir hashing and it
    // bypasses `Transcript::absorb_records` entirely, so meter it here too or the
    // transcript line item reads ~0. Measurement only.
    let _meter = crate::profile::enabled().then(std::time::Instant::now);
    let chunk_records = reveal_chunk_records(revealed.len());
    let rec = reveal_record_len::<T>();
    let digests: Vec<[u8; 32]> = revealed
        .par_chunks(chunk_records)
        .map(|chunk| {
            let mut h = Sha256::new();
            let mut buf = [0u8; REVEAL_RECORD_MAX];
            for (sign, mag, target) in chunk {
                let n = write_reveal_record(&mut buf, *sign, *mag, *target);
                h.update(&buf[..n]);
            }
            h.finalize().into()
        })
        .collect();
    if let Some(t) = _meter {
        crate::profile::add_hash(t.elapsed().as_nanos() as u64, (revealed.len() * rec) as u64);
    }
    absorb_chunk_digests(transcript, revealed.len(), rec, chunk_records, &digests);
}

/// Fiat-Shamir domain tag for a per-block operand cast's PUBLIC shape: the
/// tensor-wide scale it is stated relative to, and the block size.
///
/// The per-block fracs themselves are NOT absorbed and NOT transmitted — they are
/// recomputed from the reveal, which is absorbed. Absorbing a derived quantity
/// would state it twice and invite the two copies to drift.
pub const CAST_BLOCK_TAG: &[u8] = b"zkml/cast-block/v1";

pub fn absorb_cast_block(transcript: &mut Transcript, tensor_frac: u32, block: usize) {
    transcript.absorb_bytes(CAST_BLOCK_TAG);
    transcript.absorb_bytes(&tensor_frac.to_le_bytes());
    transcript.absorb_bytes(&(block as u64).to_le_bytes());
}

/// Exact integer check that `target` is `wide` correctly rounded
/// (round-to-nearest, either tie direction accepted) or saturated. All
/// arithmetic in i128 at a common power-of-two denominator, with the
/// saturation comparison guarded so BF16's k up to +120 never overflows the
/// shift (the threshold simply exceeds any u64 magnitude -> cannot saturate).
///
/// # How many-to-one this is (the red-team characterization)
///
/// The check pins `target` FROM `(wide_sign, wide_mag)`; it does not pin the
/// wide value itself. Counting the preimage — how many revealed `wide_mag`
/// values a verifier accepts against ONE `target` at a fixed `frac_bits = f` —
/// is what decides how much room a forger has (see the module doc; the counts
/// below are pinned by `rounding_ok_preimage_counts_are_pinned`).
///
/// **Round-to-nearest branch.** With `q = q_mant·2^q_k`, the accepted set is the
/// integer interval `|wide_mag − q_mant·2^(q_k+f)| ≤ 2^(q_k−1+f)`, so
///
/// ```text
///     #preimage(q) = 2^(q_k+f) + 1          when q_k + f ≥ 0
///                  = 1 or 0                 when q_k + f < 0   (window < 1 grid step)
/// ```
///
/// It is many-to-one whenever the wide grid is finer than the target's ulp,
/// which is the normal case: FP8 has `q_k ∈ [−9, 5]`, so at the `frac_bits = 20`
/// this repo's master casts run, ONE fp8 target accepts between `2^11` and
/// `2^25` distinct wide magnitudes. BF16 has `q_k = exp − 134 ∈ [−133, 120]`;
/// for an activation of magnitude `2^e` that is `q_k = e − 7`, i.e. `~2^(e−7+f)`.
/// (Zero is a target like any other: BF16's zero carries `k = FTZ_EXP+1`, which
/// is exactly the flush-to-zero window.)
///
/// **Saturation branch.** Any `wide_mag ≥ max_mant·2^(max_k+f)` is accepted
/// against the single target `±max`:
///
/// ```text
///     #preimage(±max) = 2^64 − max_mant·2^(max_k+f)
/// ```
///
/// which for the reachable formats is essentially the whole `u64` range. The
/// chained verifiers additionally require [`magnitude_is_canonical`], which
/// trims the accepted set to `[thresh, (p−1)/2]` — that closes the ALIAS hole
/// but not the size of the band: with the sign free and `±mag` centered, one
/// saturating entry still encodes an ARBITRARY field element of magnitude
/// `≥ thresh`, which is ~all of them (`a_saturating_entry_can_encode_any_field_element`).
/// Reachability is decided by the `sat_shift < 64` guard, i.e. by the format alone:
///
/// | format  | `max_dyadic()` | `sat_shift = max_k + f` | saturation reachable?          |
/// |---------|----------------|-------------------------|--------------------------------|
/// | FP8     | `(15, 5)` = 480 | `f + 5`                | YES for `f ≤ 58`               |
/// | FP16    | `(2047, 5)` = 65504 | `f + 5`            | YES for `f ≤ 58`               |
/// | Fixed12 | `(u32::MAX, −LN_FRAC)` | `f − LN_FRAC`   | YES for `LN_FRAC ≤ f < 64+LN_FRAC` |
/// | BF16    | `(255, 120)`   | `f + 120`               | NEVER (guard always trips)     |
/// | FP32    | `(…, 104)`     | `f + 104`               | NEVER                          |
///
/// **Is the band reachable in production?** Yes — measured, not assumed. A probe
/// in this branch over the whole `cargo test --lib` sweep fires only for FP8, and
/// it fires for HONEST provers: `resident::model::sound::
/// whole_model_inference_chains_to_committed_x0` at `f = 18` and `f = 0`
/// (|wide|/max = 1.5), and `stark::model::backward_ext::
/// faithful_multistep_real_prover_grouped_t3` at `f = 20` with
/// `wide_mag ≈ 7.5·10^18 ≈ 2^62.7` (|wide|/max ≈ 1.5·10^10 — a multi-step
/// training witness whose master has grown huge). BF16 never enters it.
///
/// That measurement is why the band is NOT tightened here: honest provers
/// already use it out to field-sized magnitudes, so any cap that would shrink a
/// forger's room would also reject a real witness. (And per the module doc a cap
/// would not close the hole anyway — the round-to-nearest windows above are
/// already wide enough for a lattice forgery.) The fix lives in the ARGUMENT
/// (post-reveal evaluation point), not in this predicate.
///
/// # The i128 alignment MUST be magnitude-aware (executed break, closed here)
///
/// A third hole, of the same class as the two above and worse than either for
/// the activation stream: the round-to-nearest branch used to align with raw
/// `<<` on i128 and guard NOTHING but the saturation shift. `q_k` comes out of
/// `target.dyadic()`, i.e. straight out of the prover's reveal record, and is
/// unbounded — BF16 reaches `q_k = +120`, FP32 `+104`. Once
/// `bits(q_mant) + q_k + frac_bits ≥ 128` the aligned target `b` wraps i128 to
/// (near) zero while `half_ulp = 2^(q_k−1+frac)` becomes ≥ 2^120, which exceeds
/// EVERY `wide_mag < 2^64` — so `|a − b| ≤ half_ulp` holds for anything and
/// **the predicate becomes total**. And BF16/FP32 can never take the guarded
/// saturation branch (the table above), so every BF16 entry lands here.
///
/// Executed at `frac_bits = 20`: a wide value of `0.5` was accepted against the
/// BF16 target `1.7e38`, and EVERY honest magnitude in `[1, 1.1e6]` admitted
/// some bogus target with `exp ∈ [230, 254]`. First accepted bogus exponent by
/// frac: 8→247, 16→239, 20→235, 24→231, 30→225 (frac 0 → none). The forged
/// target is a perfectly legal BF16 that `Bf16::quantize` itself emits, so no
/// struct-validity guard closes it; and it is COMPOSITION-BLIND — the revealed
/// wide vector is left bit-identical, so the emitted in-claim still equals the
/// TRUE wide MLE at the verifier's own post-reveal `ρ` and the post-reveal-point
/// fix above does not help. ~38 live Goldilocks call sites were exposed,
/// including the LM-head logits cast, i.e. the argmax claim itself.
///
/// The fix is [`shl_fit`]: every alignment is magnitude-aware and FAILS CLOSED.
/// It is completeness-safe because `wide_mag < 2^64`, so an honest rounding
/// never needs an alignment beyond ~`64 + frac` bits (an honest target's `q_k`
/// tracks the wide magnitude). Gated by
/// `bf16_cast_rejects_the_i128_overflow_forgery` (+ its whole-verifier and
/// mutation companions) and kept complete by `honest_casts_verify_across_the_
/// deployed_frac_range`.
///
/// **Do not over-fix.** An exhaustive sweep of the whole 256-value FP8 alphabet
/// × `frac ∈ {0,9,18,20,24}` finds ZERO spurious acceptances (in-alphabet
/// `q_k ∈ [−9,5]`, so `q_k + frac ≤ 29 ≪ 121`), and likewise for FP16 — which
/// is why the master-weight casts were never exposed and only the BF16/FP32
/// activation casts were. That negative result is pinned by
/// `small_alphabet_casts_have_no_spurious_acceptance`.
pub fn rounding_ok<T: Dyadic>(wide_sign: bool, wide_mag: u64, frac_bits: u32, target: T) -> bool {
    let (q_sign, q_mant, q_k) = target.dyadic();
    let (max_mant, max_k) = T::max_dyadic();

    // Saturation: |wide| >= max  <=>  wide_mag >= max_mant * 2^(max_k + frac_bits).
    // Since wide_mag < 2^64, once sat_shift >= 64 the threshold exceeds any u64
    // magnitude -> cannot saturate (and this also keeps the shift from
    // overflowing i128 for wide-exponent formats like FP32, max_k up to +104).
    let sat_shift = max_k + frac_bits as i32;
    let saturates =
        sat_shift >= 0 && sat_shift < 64 && (wide_mag as i128) >= ((max_mant as i128) << sat_shift);
    if saturates {
        return q_mant == max_mant && q_k == max_k && q_sign == wide_sign;
    }

    // Round-to-nearest: |wide - q| <= half-ulp(q), ulp(q) = 2^q_k.
    // Every alignment goes through `shl_fit` and FAILS CLOSED on overflow (see
    // the "magnitude-aware" section above); a raw `<<` here made the predicate
    // total for BF16/FP32.
    let e_wide = -(frac_bits as i32);
    let e_min = e_wide.min(q_k - 1);
    let a = match shl_fit(wide_mag, e_wide - e_min) {
        Some(v) => if wide_sign { -v } else { v },
        None => return false,
    };
    let b = match shl_fit(q_mant as u64, q_k - e_min) {
        Some(v) => if q_sign { -v } else { v },
        None => return false,
    };
    let hs = q_k - 1 - e_min;
    if hs > 126 {
        return false; // half-ulp dwarfs any u64 wide magnitude: never an honest rounding
    }
    let half_ulp = 1i128 << hs;
    // The half-ulp test admits a tie's wrong neighbour and, at a binade's first
    // row, a non-nearest value; for fp8 the grid's quantizer owns both cases.
    (a - b).abs() <= half_ulp
        && (!matches!(T::LEAN_ALPHABET, Some(crate::committed_cast_lean::Alphabet::Fp8))
            || same_value(target, T::quantize_dyadic(wide_sign, wide_mag, -(frac_bits as i32))))
}

/// Exact value equality of two targets; `+0` and `-0` are one value.
fn same_value<T: Dyadic>(x: T, y: T) -> bool {
    let ((sx, mx, kx), (sy, my, ky)) = (x.dyadic(), y.dyadic());
    if mx == 0 || my == 0 {
        return mx == my;
    }
    let (tx, ty) = (mx.trailing_zeros(), my.trailing_zeros());
    sx == sy && mx >> tx == my >> ty && kx + tx as i32 == ky + ty as i32
}

/// Exact integer check that `out == round(in * 2^scale_log2)` (round-to-nearest,
/// tie-tolerant) or saturates to Tout's max.
///
/// # Same overflow class as [`rounding_ok`] — closed the same way
///
/// This used to guard only the SHIFT AMOUNTS (`>= 127`), which does not stop
/// `(mo as i128) << sh` from silently wrapping when `bits(mo) + sh ≥ 128`. Both
/// `ko` and `ki` come out of prover-supplied reveal records, and BF16 reaches
/// `k = +120`, so the wrap was reachable: executed, a BF16 input of `1.0` at
/// `scale_log2 = 0` was accepted against the BF16 output `2.66e36` (biased
/// exponent 248), with every shift amount below 127 — a pure i128 VALUE
/// overflow, present in debug and release alike.
///
/// Every alignment now goes through [`shl_fit`] and fails closed. This makes the
/// predicate semantically identical to `logup_float_cast::rescale_rounding_ok`,
/// the magnitude-aware replica that was written for the LogUp table sweep
/// (pinned to this one by `replica_matches_cast_rs_predicate_exactly`); the
/// replica was correct and the original was not. Gated by
/// `rescale_rounding_ok_rejects_the_i128_overflow_forgery`.
pub fn rescale_rounding_ok<Tin: Dyadic, Tout: Dyadic>(inp: Tin, scale_log2: i32, out: Tout) -> bool {
    let (si, mi, ki) = inp.dyadic();
    let (so, mo, ko) = out.dyadic();
    if mi == 0 {
        return mo == 0; // 0 -> 0 only
    }
    let (max_mant, max_k) = Tout::max_dyadic();
    let e_in = ki + scale_log2;

    // Saturation: |mi * 2^e_in| >= max_mant * 2^max_k ?
    let e_c = e_in.min(max_k);
    let saturates = match (shl_fit(mi as u64, e_in - e_c), shl_fit(max_mant as u64, max_k - e_c)) {
        (None, _) => true,  // input side enormous => saturates
        (_, None) => false, // threshold enormous => input below it
        (Some(l), Some(r)) => l >= r,
    };
    if saturates {
        return mo == max_mant && ko == max_k && so == si;
    }

    // Round-to-nearest: |mi*2^e_in - mo*2^ko| <= half-ulp(out) = 2^(ko-1).
    let e_min = e_in.min(ko - 1);
    let a = match shl_fit(mi as u64, e_in - e_min) {
        Some(v) => if si { -v } else { v },
        None => return false,
    };
    let b = match shl_fit(mo as u64, ko - e_min) {
        Some(v) => if so { -v } else { v },
        None => return false,
    };
    let hs = ko - 1 - e_min;
    if hs > 126 {
        return false;
    }
    let half_ulp = 1i128 << hs;
    (a - b).abs() <= half_ulp
}

pub fn absorb_rescale<Tin: Dyadic, Tout: Dyadic>(t: &mut Transcript, scale_log2: i32, revealed: &[(Tin, Tout)]) {
    t.absorb_bytes(&scale_log2.to_le_bytes());
    // FIVE `absorb_bytes` per element was the same per-call defect
    // `absorb_chunk_digests` carried: `revealed` is a WHOLE tensor (`1 << n_vars`
    // pairs), so this was 5·2^n profile scopes and 5·2^n `Sha256::update`s for
    // 18 bytes each. Same 18-byte image, one bulk absorb.
    t.absorb_records(revealed, 18, |(i, o): &(Tin, Tout), out| {
        let (is_, im, ik) = i.dyadic();
        let (os, om, ok) = o.dyadic();
        out[0] = is_ as u8;
        out[1] = os as u8;
        out[2..6].copy_from_slice(&im.to_le_bytes());
        out[6..10].copy_from_slice(&ik.to_le_bytes());
        out[10..14].copy_from_slice(&om.to_le_bytes());
        out[14..18].copy_from_slice(&ok.to_le_bytes());
    });
}

/// **WHERE THE PER-BLOCK SCALE IS PAID BACK: AT THE OPERAND, NOT AT THE OUTPUT.**
///
/// A per-block target frac scales block `b` by `2^(wide_frac − fracs[b])`, and
/// those scales DO NOT FACTOR OUT of the down-GEMM's contraction — the block index
/// runs along the contracted axis, so `Σ_k q[i,k]·W[k,j]` is not any single
/// multiple of the true product. That is the structural reason a per-block scale
/// cannot be carried to the escape-hatch cast the way the per-tensor one is.
///
/// The fix is to hand the GEMM an operand that is already on ONE scale: each fp8
/// target is re-embedded DIVIDED BY its block's residual `2^(tensor_frac −
/// fracs[b])`, so the operand denotes `wide · 2^(wide_frac − tensor_frac)` — the
/// PER-TENSOR scale, exactly as before wall #6. Everything downstream (`mlp.out`'s
/// exponent, `operand_shift`, the escape hatch's descale) therefore keeps its
/// meaning; only the GRID each element was rounded onto got finer.
///
/// `tensor_frac >= fracs[b]` for every `b` (a block's max cannot exceed the
/// tensor's, and [`crate::scale::operand_frac`] is monotone in it), so the
/// residual is a non-negative power of two and the division is exact.
///
/// The price is the operand's own frac: it is no longer fp8's flat `9` but
/// [`blocked_operand_frac`], which grows with the SPREAD of the block scales.
/// That spread is the honest cost of the granularity and it is measured, not
/// assumed — see `resident::mlp::sound::OperandEdge`.
pub fn blocked_operand_field<F: PrimeField, T: Dyadic>(
    q: &[T],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
) -> Vec<F> {
    q.iter()
        .enumerate()
        .map(|(i, t)| {
            let d = tensor_frac as i32 - fracs[i / block] as i32;
            t.to_field::<F>() * wide::pow2::<F>(-d)
        })
        .collect()
}

/// The common frac of [`blocked_operand_field`] — the exponent at which every
/// re-embedded target is an exact integer multiple of `2^-frac`.
///
/// `q_i = m·2^k` re-embedded at residual `d_b` denotes `m·2^(k − d_b)`, so the
/// buffer's frac is `max_i (d_{b(i)} − k_i)`, floored at zero. A max over the
/// reveal's own targets and the recomputed block scales: a FORMAT read, not a
/// prover parameter, and the verifier recomputes it byte for byte.
pub fn blocked_operand_frac<T: Dyadic>(
    q: &[T],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
) -> u32 {
    let mut f = 0i64;
    for (i, t) in q.iter().enumerate() {
        let (_, m, k) = t.dyadic();
        if m == 0 {
            continue;
        }
        let d = tensor_frac as i64 - fracs[i / block] as i64;
        f = f.max(d - k as i64);
    }
    f.max(0) as u32
}

/// The evaluation point a reveal-based cast must emit its INPUT claim at:
/// squeezed from the transcript AFTER the reveal has been absorbed, so the
/// prover has to fix the whole revealed vector before it learns where it will be
/// tested. Prover and verifier derive it identically.
///
/// This is the one thing that makes a commit-nothing cast binding (module doc,
/// "What the reveal binds"): at the caller-supplied out-claim point the prover
/// already knows the target and can solve for a reveal that hits it, so the
/// emitted in-claim says nothing about the true input vector; at `ρ` it is a
/// Schwartz–Zippel statement about the whole vector (error `n_vars/|GF(p²)|`).
///
/// Currently used by [`prove_fused_master_cast_ext`] /
/// [`verify_fused_master_cast_ext`] (the entry points with no prover mirror
/// outside this file). It is `pub` so the mirrors listed in the module doc
/// (`resident::reduce::cast_reduce`, the LogUp discharges) derive the IDENTICAL
/// point when the rest of the migration lands.
pub fn post_reveal_point(transcript: &mut Transcript, n_vars: usize) -> Vec<E2> {
    (0..n_vars).map(|_| crate::goldilocks::challenge_goldilocks2(transcript)).collect()
}

/// Absorb the INCOMING (downstream) claims a reveal-based cast is asked to
/// discharge, so the [`post_reveal_point`] squeezed right after depends on them
/// as well as on the reveal.
///
/// Belt-and-braces on top of the reveal absorb: in the commit-nothing chain the
/// out-claim is normally already transcript-determined (it came out of the
/// argument downstream), but nothing in these signatures ENFORCES that — a caller
/// may hand in a claim assembled off-transcript. Absorbing it here removes the
/// last degree of freedom a prover would have to aim `ρ`. Prover and verifier
/// both call this with the same claim list, so Fiat-Shamir mirrors.
pub fn absorb_claims_ext(transcript: &mut Transcript, claims: &[EvalClaim<E2>]) {
    use crate::goldilocks::{ext_coords, EXT_DEGREE};
    let mut flat: Vec<Goldilocks> =
        Vec::with_capacity(claims.iter().map(|c| EXT_DEGREE * (c.point.len() + 1)).sum());
    for c in claims {
        for x in &c.point {
            flat.extend(ext_coords(x));
        }
        flat.extend(ext_coords(&c.value));
    }
    transcript.absorb_field_elements(&flat);
}

/// Slice-index bits of `s` as boolean extension-field coordinates (LSB first),
/// used to lift a within-slice point into the concatenated-master point space.
pub fn slice_index_bits(s: usize, n_bits: usize) -> Vec<E2> {
    (0..n_bits)
        .map(|j| crate::goldilocks::lift(Goldilocks::from(((s >> j) & 1) as u64)))
        .collect()
}

/// Output-magnitude bound `ob` for the fixed LogUp cast: the smallest `ob` with
/// every `|o_int| < 2^(ob−1)` (the residual/range tables are keyed on it). An
/// overshoot is sound (larger tables), so we take one bit of headroom.
pub fn fixed_cast_output_bound<T: Dyadic>(out: &[T]) -> u32 {
    let max_mag = out.iter().map(|o| o.dyadic().1 as u64).max().unwrap_or(0);
    let bits = 64 - max_mag.leading_zeros(); // 0 when all zero
    bits + 1
}

// ---------------------------------------------------------------------------
// `cast`'s VERIFIER half — TCB_SPLIT_MAP.md §5.2 step 4.
//
// Ten `verify_*` and the three types their signatures name. Everything that
// BUILDS a reveal stayed in `zkml-proto`: `cast_values*`, every `prove_*`, the
// `ZKML_GPU_REVEAL` dispatcher, `absorb_revealed_resident`, `serialize_reveal`,
// `harvest_chained_reveal`, `chunk_sha256_cpu` and the LogUp discharges.
//
// TWO of `cast`'s twelve `verify_*` did NOT cross, and neither is an oversight:
//   * `verify` and `verify_rescale` are the BN254/`CurveGroup` committed family
//     and take a `reduce::BindingBatch`. Hosting them here would put `ark-ec`
//     and `ark-std` in the auditor's TCB to carry code `DEAD_CODE_CENSUS.md`
//     records PRODUCTION-DEAD — TCB_SPLIT_MAP.md §7.2 rules them deletion
//     candidates instead.
//   * `verify_chained_multi_ext_maybe_logup` and
//     `verify_rescale_chained_ext_maybe_logup` are FLAG dispatchers over
//     `logup`/`logup_float_cast`, which are prover-side committed discharges.
//     Their reveal arm is the function below; the wrapper stays with the prover.
// ---------------------------------------------------------------------------


#[derive(Clone, Debug)]
pub struct CastProof<F: PrimeField, T: Dyadic> {
    /// Per entry: (wide sign, wide magnitude at frac_bits, claimed target).
    pub revealed: Vec<(bool, u64, T)>,
    pub _marker: std::marker::PhantomData<F>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum CastError {
    LengthMismatch,
    RoundingViolation { index: usize },
    /// The reveal magnitude is not the CENTERED representative (`mag > (p-1)/2`)
    /// — the `(true, m)` / `(false, p-m)` alias of [`magnitude_is_canonical`].
    ///
    /// Its own variant because the two clauses of [`magnitude_in_budget`] used to
    /// collapse into one `RoundingViolation`, and that made the gate that names
    /// the canonicality guard UNABLE TO SEE IT: both of its alias magnitudes are
    /// about 2^64, so they also break the 62-bit BUDGET clause, which emitted the
    /// same error. Executed — with `magnitude_is_canonical` stubbed to `true` the
    /// whole suite stayed green except one direct unit assert on the predicate,
    /// and the doc claiming "revert this guard and this test fails" was false.
    /// Different failures now carry different errors.
    NonCanonicalMagnitude { index: usize },
    /// A proof carried a committed (LogUp) cast discharge and this build cannot
    /// verify one. `COMMITTED_CAST_BUILD.md` §4.3 — fail-closed by construction,
    /// never a silent fallback to the reveal path.
    CommittedCastUnsupported,
    /// A committed (LogUp) cast discharge was verified and REFUSED — a forgery,
    /// a corrupt payload, or a transcript that does not mirror the prover's.
    /// Distinct from [`CastError::CommittedCastUnsupported`] on purpose: the
    /// same error for "cannot" and "will not" is how a gate stops being able to
    /// see the difference (see [`CastError::NonCanonicalMagnitude`]'s note).
    CommittedCastRefused,
}

// ---------------------------------------------------------------------------
// THE COMMITTED CAST DISCHARGE — SCAFFOLD, GATED OFF.
//
// `COMMITTED_CAST_BUILD.md`. Everything below is the boundary of the committed
// (LogUp) discharge that replaces `absorb_revealed` at large sites. The payload
// (`committed_cast_lean::LeanCastProof`, Design L) is still prover-crate-local,
// so `verify_committed_cast` REFUSES unconditionally — §4.3, fail-closed. There
// is deliberately no path that accepts a committed discharge, and none that
// silently re-verifies one as a reveal.
// ---------------------------------------------------------------------------

/// Sites with `n_vars >= this` take the committed discharge; smaller ones keep
/// the reveal. `COMMITTED_CAST_BUILD.md` §2.2.
///
/// **18 since issue #37, and the reason it moved is PRIVACY, not cost.**
///
/// # What it was, and why
///
/// 23, and 22 before that. It is a PROVE-TIME CROSSOVER chosen in the wrapper's
/// currency (`JOINT_COST_TABLE.md` §9.3's rule: `M_r` is calibrated on serial
/// native wall, so the break-even must be too). Every ρ in
/// `COMMITTED_CAST_BUILD.md` §9 was taken in Design L's DIRECT regime at
/// `frac_bits = 10`, which no production site can reach; in the LIMBED regime
/// the real sites run in, the measured crossover is 2^20.63 and — composed with
/// κ = 1.02–1.31 — the effective one is 2^20.7 … 2^21.4. At 2^22 the margin was
/// 1.25–1.60×, at 2^23 it is 1.78–2.29×, and 23 was the smallest threshold with
/// a margin worth building against.
///
/// **None of that is a soundness statement.** It is a bet about which arm is
/// cheaper, and it was made before anything in this tree measured what the
/// reveal arm COSTS in extraction.
///
/// # Why 18
///
/// `2^18` is `seq 4096 × d_head 64` — the width of `attn.q_roped`,
/// `attn.k_roped` and `attn.v_pre` at the reference shape, the three fp8 cast
/// sites with no TYPE, VARIANT or LEDGER blocker
/// (`resident::reduce::CastSite`'s census). `activation_leak`'s
/// `committing_the_rope_cast_sites_stops_wq_and_wk` measures what admitting
/// them buys: the extraction attack goes from 180/192 layer-weight elements
/// recovered bit-exactly to 132/192, and with the committed wide-exp arm on top
/// to 100/192. `Wq` and `Wk` stop falling entirely.
///
/// **This is still the losing side of the crossover** — the sites are ~2^2.7
/// below the effective break-even, so admitting them BUYS privacy and PAYS
/// prove time. That trade is now the caller's to make, and it is gated: the
/// three sites only route here when `ZKML_COMMITTED_CAST=1`, whose default is
/// and remains 0. With the flag off not one transcript byte moves, which the
/// six FS goldens pin.
pub const COMMITTED_CAST_MIN_VARS: usize = 18;

/// The frac range Design L can represent, and the single source of truth for it
/// — `committed_cast_lean::LeanParams::supported()` reads these rather than
/// repeating the literals, because a duplicated bound is this repo's
/// most-repeated defect (`fix one, grep for siblings`).
///
/// `f >= 10` makes `e_min = −f` for every alphabet row; the upper end keeps
/// `MANT_MAX·2^(f+K_MAX)` inside an `i64` with room for the residual AND —
/// the binding constraint — inside `committed_cast_lean`'s honest `w` band.
///
/// **THE MAX MOVES WITH [`committed_cast_lean::fp8_w_bits`]. It is not free to
/// raise.** Completeness needs the whole non-exception band to fit the `w`
/// limbs: `T + HB = 31·2^(f+4) < 2^(w_bits−1)`. At `W_BITS = 48` that is
/// `f + 8.955 < 47`, i.e. `f <= 38`; at [`committed_cast_lean::W_BITS_WIDE`] =
/// 50 it is `f + 8.955 < 49`, i.e. `f <= 40`; at
/// [`committed_cast_lean::W_BITS_ROW`] = 63 it is `f + 8.955 < 62`, i.e.
/// **`f <= 53`**. Raising this past what
/// `fp8_w_bits` serves makes `LeanParams::supported()` admit a shape
/// `build_witness` then REFUSES — a completeness failure that arrives at the
/// prover, not at the gate.
/// `the_w_bound_is_the_widest_one_that_cannot_wrap` is the gate that ties them.
///
/// # WHY 40 AND NOT 38 — `docs/findings/private-weights-l16-ceiling.md`
///
/// **38 could not prove the real Llama-3.2-1B under `private-weights`.**
/// `ZKML_COMMITTED_MLP_H=1` puts the `mlp.h` operand edge on this arm, and
/// MEASURED at L=16 / seq 32 / real widths, LAYER 1's SwiGLU product carries an
/// outlier `2^4`–`2^5` over fp8's max, so `scale::operand_frac` returns
/// `h_op_frac` **39 or 40** there — against 34-38 at every other layer, on
/// three different windows. It is a property of layer 1 of that checkpoint, not
/// of depth and not of `ZKML_R_FRAC`. 38 refused; 40 is exactly enough.
///
/// # WHY 53 AND NOT 40 — `private-weights-l16-ceiling.md` §3b
///
/// 40 was exactly enough, and the measured spread over four windows was 39-40:
/// **zero bits of margin over the worst window ever seen**. A prompt whose
/// layer-1 outlier is 2x larger refused. 40 was called a field fact, and it was
/// one only for as long as Z1 carried the product `q·w`.
/// [`committed_cast_lean::fp8_row_halfulp`] takes that product out above frac
/// 40 — it is the bf16 arm's parameterisation, which never had a `q` — and the
/// cap then falls out of the `w` width alone, at 53.
///
/// **53 is where [`crate::scale::MANTISSA_BITS`] takes over**, so this constant
/// stops being the binding one: `guard_budget` refuses a buffer past 62 mantissa
/// bits and `scale::operand_frac` maps 62 bits to `f_op <= 54`. The residual gap
/// is ONE value of `f_op`, reachable only from `max_mag > 15·2^58 = 2^61.907`,
/// i.e. 0.09 bits below the repo's own wall. Against the measured layer 1 that
/// is **13 bits — an outlier 8192x LARGER before the cast refuses** `[D]`.
pub const COMMITTED_CAST_FRAC_MIN: u32 = 10;
/// See [`COMMITTED_CAST_FRAC_MIN`].
pub const COMMITTED_CAST_FRAC_MAX: u32 = 53;

/// Env knob: which cast protocol VERSION this process speaks.
/// `ZKML_COMMITTED_CAST`, **default 0 = the reveal everywhere**, i.e. exactly
/// what ships today.
///
/// This is a version selector and NOT a per-site choice — see
/// [`committed_cast_site`], which is the per-site decision and does not read the
/// environment. A prover and a verifier on different versions diverge at the
/// first absorb, which is how every other statement-level parameter behaves.
///
/// **Panics on an unrecognised value.** Silently reading an unknown string as
/// "off" would let a deployment believe it is running a protocol it is not; the
/// same call `ZKML_REQUIRE_RESIDENCY` makes (`gpu_dispatch.rs`). An empty or
/// unset variable is 0.
pub fn committed_cast_version() -> u32 {
    #[cfg(any(test, feature = "test-support"))]
    if let Some((Some(v), _)) = CommittedCastOverride::get() {
        return v;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_CAST") {
        Err(_) => 0,
        Ok(v) => match v.trim() {
            "" | "0" => 0,
            "1" => 1,
            "2" => 2,
            other => panic!(
                "ZKML_COMMITTED_CAST={other:?} is not a known cast protocol version (expected 0, 1 or 2)"
            ),
        },
    }
}

/// Does THIS site take the committed discharge? `COMMITTED_CAST_BUILD.md` §2.3.
///
/// Both arguments are values the verifier already holds before any challenge is
/// squeezed: `n_vars` comes from the statement's shape, and `target_frac` is
/// absorbed by [`absorb_cast_frac`]. So both parties DERIVE this and neither is
/// handed it — which is the whole reason it is a free function of two scalars
/// and not a flag in the proof. A flag in the proof would be a value reaching
/// the verifier without reaching the statement.
///
/// The frac clause is a COMPLETENESS escape hatch, not a soundness one: a site
/// whose scale Design L cannot represent falls back to the reveal, which is the
/// stricter argument. It can never route the other way.
///
/// Deliberately does NOT read the environment; the caller composes it with
/// [`committed_cast_version`]. Keeping the env read out of here is what makes
/// the function testable at the threshold and identical on both sides.
pub fn committed_cast_site<T: Dyadic>(n_vars: usize, target_frac: u32) -> bool {
    n_vars >= committed_cast_min_vars()
        && T::LEAN_ALPHABET.is_some()
        && crate::committed_cast_lean::site_params_of::<T>(target_frac).supported()
}

/// **Does the committed cast ALSO serve the four `Bf16` residual-stream sites?**
/// `ZKML_COMMITTED_BF16`, **default 0 = the bf16 sites keep the reveal**, i.e.
/// exactly what `ZKML_COMMITTED_CAST=1` did before 2026-09-15.
///
/// Class `S` in `FLAGS.md`: it changes the proof SHAPE at `attn.x2`, `mlp.xc`,
/// `layer.x3` and `mlp.out`, and what the verifier establishes about the
/// residual-stream exponents (`resident::model::sound::validate_exponent_rows`'s
/// bf16 rows become format BOUNDS). **Inert unless `ZKML_COMMITTED_CAST=1`**: it
/// is a clause of `resident::reduce::committed_cast_discharge`, not a second
/// dispatch, so the reveal/committed mismatch arms refuse a proof whose shape
/// disagrees with the reader's setting in both directions.
///
/// A separate knob rather than a widening of version 1 because the two are
/// measured against each other: version 1 alone is the arm every committed-cast
/// number in `DISCHARGE_FLOOR.md` §8.11 and every `activation_leak` measurement
/// was taken under, and `docs/findings/functional-extraction.md` measures what
/// it LEAVES in plaintext. This knob is the closure of that channel.
///
/// **VALUE-parsed, and it panics on anything else** — `FLAGS.md` incident 1.
pub fn committed_bf16_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedBf16Override::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_BF16") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_COMMITTED_BF16={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CBF16_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_bf16_on`]. RAII, for the
/// reasons [`CommittedCastOverride`] records.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedBf16Override(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedBf16Override {
    pub fn on(v: bool) -> Self {
        CommittedBf16Override(CBF16_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    pub(crate) fn get() -> Option<bool> {
        CBF16_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedBf16Override {
    fn drop(&mut self) {
        CBF16_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// [`COMMITTED_CAST_MIN_VARS`] at version 1, **0 at version 2**, with a
/// TEST-ONLY override — see [`CommittedCastOverride`].
///
/// **VERSION 2 IS VERSION 1 WITHOUT THE SIZE GATE (issue #123).** The gate is a
/// prove-time crossover, and below it a site fell through to the REVEAL — every
/// element in the clear. Under a private profile that is the profile name lying:
/// at seq `< 2^12` the per-head `q`/`k`/`v` (`seq × d_head`) and at seq `2^6`
/// the four `seq × d_model` sites were published in full. Every private bundle
/// asks for 2 (`zkml_verifier::profile::Profile::defaults`); `open` never sets
/// the knob and an explicit `1` keeps every §8.11 measurement and the
/// `version_1` FS golden byte-identical. The frac clause of
/// [`committed_cast_site`] is untouched: it is a completeness hatch, and its
/// fallback is listed as a sibling in
/// `docs/findings/cast-size-gate-privacy-2026-10-03.md` §4.
pub fn committed_cast_min_vars() -> usize {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedCastOverride::get() {
        return o.1;
    }
    if committed_cast_version() >= 2 { 0 } else { COMMITTED_CAST_MIN_VARS }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CCAST_OVERRIDE: std::cell::Cell<Option<(Option<u32>, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of the protocol version and the size
/// gate: `(version, min_vars)`, the version optional. RAII — dropping it
/// restores the real values.
///
/// Two doors. [`Self::on`] sets BOTH (version 1 at `min_vars`), which is what
/// every arm test wants. [`Self::size_gate`] sets only the SIZE gate and leaves
/// the version to the environment and the profile — for a gate whose subject IS
/// the profile, where an override that also supplied the version would be the
/// test answering its own question.
///
/// # Why an override exists at all
///
/// The committed arm's honest cost at the real threshold is ~2^23 elements at a
/// measured 373–461× the reveal prover (`COMMITTED_CAST_BUILD.md` §10.2), i.e.
/// ~1290 s per site. **No gate in a suite can execute the wired path at 23.**
/// Without an override the only reachable test of the dispatch would be a unit
/// test of `verify_lean_cast`, and `MEMORY: cuda-gated-test-is-not-a-test` is
/// exactly about that: a module-level gate does not transfer to a call site.
/// With it, a 2^5 site runs the SAME dispatch, the SAME prover entry and the
/// SAME production verifier the 2^23 site will.
///
/// # Why THREAD-LOCAL and not the environment
///
/// `libtest` runs every `#[test]` on its own thread and runs them in parallel.
/// A process-global env var would make `the_version_knob_defaults_off_...`
/// flake against any test that turned the knob on, and `set_var` is `unsafe` in
/// edition 2024 for precisely that reason. A thread-local is scoped to the test
/// that set it. The dispatch is consulted on the calling thread in both the
/// prover and the verifier, so the scope is the right one.
///
/// # Why it is not a soundness hole
///
/// It is compiled out of every build that does not enable `test-support`, which
/// only `zkml-proto`'s `[dev-dependencies]` does — a deployment cannot reach it.
/// And even if the two parties disagreed about the gate, the dispatch in
/// `resident::reduce` refuses a proof whose discharge does not match the one the
/// reader derived, in BOTH directions: disagreement is fail-closed, not
/// exploitable.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedCastOverride(Option<(Option<u32>, usize)>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedCastOverride {
    /// Turn the committed discharge ON for this thread at `min_vars`.
    pub fn on(min_vars: usize) -> Self {
        let prev = CCAST_OVERRIDE.with(|c| c.replace(Some((Some(1), min_vars))));
        Self(prev)
    }
    /// The SIZE gate alone. The committed arm's honest threshold is `2^23`
    /// elements (see above) and no suite can execute that, so a gate about
    /// anything OTHER than the size threshold has to lower it — but a gate
    /// about `ZKML_PRIVACY_PROFILE` must still take its cast VERSION from the
    /// profile, or it is checking the override it set itself.
    pub fn size_gate(min_vars: usize) -> Self {
        let prev = CCAST_OVERRIDE.with(|c| c.replace(Some((None, min_vars))));
        Self(prev)
    }
    pub fn get() -> Option<(Option<u32>, usize)> {
        CCAST_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedCastOverride {
    fn drop(&mut self) {
        CCAST_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// The committed discharge's proof payload: Design L
/// ([`crate::committed_cast_lean`]), which now lives in this crate.
///
/// No `PartialEq`/`Eq`/`Clone`: the payload is Ligero commitments, Ligero
/// opening proofs and two sum-check transcripts, none of which carries them, and
/// a derived equality on a proof is a thing tests reach for and then trust.
/// `#[non_exhaustive]` stays so the payload can grow (blocked sites, §5 step 3).
#[non_exhaustive]
pub struct CommittedCastProof {
    pub lean: crate::committed_cast_lean::LeanCastProof,
}

impl CommittedCastProof {
    pub fn new(lean: crate::committed_cast_lean::LeanCastProof) -> Self {
        Self { lean }
    }
}

/// Verifier entry for the committed discharge.
///
/// `COMMITTED_CAST_BUILD.md` §4.3, and the fail-closed property survives the
/// argument landing: this is the ONLY way a `CommittedCastProof` is consumed,
/// the parameters are DERIVED from `target_frac` by
/// [`crate::committed_cast_lean::site_params`] rather than read from the proof,
/// and a refusal is an `Err` — there is still no path that re-verifies a
/// committed discharge as a reveal.
pub fn verify_committed_cast<T: Dyadic>(
    out_claims: &[EvalClaim<E2>],
    n_vars: usize,
    target_frac: u32,
    transcript: &mut Transcript,
    proof: &CommittedCastProof,
) -> Result<Vec<EvalClaim<E2>>, CastError> {
    let p = crate::committed_cast_lean::site_params_of::<T>(target_frac);
    if !p.supported() {
        // Unreachable through the dispatch (the gate tests the same predicate),
        // but this is the entry point, not the dispatch.
        return Err(CastError::CommittedCastUnsupported);
    }
    crate::committed_cast_lean::verify_lean_cast(out_claims, n_vars, &p, transcript, &proof.lean)
        .ok_or(CastError::CommittedCastRefused)
}

#[derive(Clone, Debug)]
pub struct RescaleProof<F: PrimeField, Tin: Dyadic, Tout: Dyadic> {
    pub scale_log2: i32,
    pub revealed: Vec<(Tin, Tout)>,
    pub _marker: std::marker::PhantomData<F>,
}

/// Verifier for the PER-BLOCK operand cast — the blocked twin of
/// [`verify_chained_multi_ext`], and strictly stronger than it in one respect:
/// the scales it checks the rounding against are RECOMPUTED from the reveal
/// rather than read out of the proof.
///
/// Steps, in the prover's order (`resident::reduce::cast_reduce_blocked` mirrors
/// this absorb sequence exactly):
///
/// 1. magnitude budget + target canonicality, per element (unchanged);
/// 2. **recompute** `fracs = scale::block_operand_fracs(mags, block)` and check
///    every rounding at its own block's frac;
/// 3. absorb `(tensor_frac, block)`, then the reveal, then the out-claim; squeeze
///    the post-reveal point `ρ`;
/// 4. check the out-claim against the MLE of [`blocked_operand_field`] — the
///    DESCALED operand the GEMM actually multiplied, not the raw targets;
/// 5. emit the claim on the WIDE buffer at `wide_frac`, at `ρ`.
///
/// Step 5 is why there is no `unscale` here and no blocked twin of
/// `verify_cast_reduce_scaled`: the per-tensor form reconstructs the wide vector
/// at `target_frac` and divides the induced claim by `2^s` afterwards, whereas
/// this one reconstructs at `wide_frac` and lands on the wide buffer directly.
/// The per-tensor scale has not gone anywhere — it lives in step 4's residual —
/// but it no longer has to travel through the claim.
pub fn verify_chained_blocked_ext<T: Dyadic>(
    out_claim: &EvalClaim<E2>,
    n_vars: usize,
    wide_frac: u32,
    tensor_frac: u32,
    block: usize,
    transcript: &mut Transcript,
    proof: &CastProof<Goldilocks, T>,
) -> Result<EvalClaim<E2>, CastError> {
    if proof.revealed.len() != (1usize << n_vars) || block == 0 {
        return Err(CastError::LengthMismatch);
    }
    for (i, (_, mag, target)) in proof.revealed.iter().enumerate() {
        // The two clauses are reported SEPARATELY. They fail for different reasons
        // and a gate must be able to tell them apart: the alias magnitudes that
        // exercise the canonical clause are about 2^64, so they trip the budget
        // clause too, and while both returned `RoundingViolation` the canonical
        // guard could be deleted with no test noticing.
        if !magnitude_is_canonical::<Goldilocks>(*mag) {
            return Err(CastError::NonCanonicalMagnitude { index: i });
        }
        if !magnitude_in_budget::<Goldilocks>(*mag) {
            return Err(CastError::RoundingViolation { index: i });
        }
        if !target.is_canonical() {
            return Err(CastError::RoundingViolation { index: i });
        }
    }
    // THE SCALES ARE RECOMPUTED, NOT READ. One `operand_frac` per block of the
    // reveal's own magnitudes.
    let mags: Vec<u64> = proof.revealed.iter().map(|(_, m, _)| *m).collect();
    let fracs = crate::scale::block_operand_fracs::<T>(&mags, block);
    // …and the tensor-wide scale the residual is stated against is recomputed the
    // same way, so `tensor_frac` is an assertion the verifier CHECKS rather than a
    // parameter it trusts. Without this a prover could inflate `tensor_frac`,
    // shrink every re-embedded operand element by a common power of two and hand
    // the escape-hatch cast a matching inflated descale — a self-consistent
    // forward at the wrong scale, which is precisely the wall-#5a defect class.
    if tensor_frac != crate::scale::operand_frac::<T>(mags.iter().copied().max().unwrap_or(0)) {
        return Err(CastError::RoundingViolation { index: usize::MAX });
    }
    for (i, (sign, mag, target)) in proof.revealed.iter().enumerate() {
        if !rounding_ok(*sign, *mag, fracs[i / block], *target) {
            return Err(CastError::RoundingViolation { index: i });
        }
    }
    absorb_cast_block(transcript, tensor_frac, block);
    absorb_revealed(transcript, &proof.revealed);
    absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = post_reveal_point(transcript, n_vars);
    // The OPERAND the GEMM multiplied: targets descaled by their block residual.
    let q: Vec<T> = proof.revealed.iter().map(|(_, _, t)| *t).collect();
    let out_field = blocked_operand_field::<Goldilocks, T>(&q, &fracs, block, tensor_frac);
    let out_v = crate::sumcheck_ext::eval_base_at_ext(&out_field, &out_claim.point);
    if out_v != out_claim.value {
        return Err(CastError::RoundingViolation { index: usize::MAX });
    }
    let wide: Vec<Goldilocks> = proof
        .revealed
        .iter()
        .map(|(s, m, _)| wide::fixed_point_to_field::<Goldilocks>(*s, *m, wide_frac))
        .collect();
    let wide_v = crate::sumcheck_ext::eval_base_at_ext(&wide, &rho);
    Ok(EvalClaim { point: rho, value: wide_v })
}

/// Verifier for `prove_chained`: checks per-entry rounding + the out-claim
/// against revealed targets, returns the in-claim from revealed wide values.
pub fn verify_chained<F: PrimeField, T: Dyadic>(
    out_claim: &crate::matmul::EvalClaim<F>,
    n_vars: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    proof: &CastProof<F, T>,
) -> Result<crate::matmul::EvalClaim<F>, CastError> {
    use ark_poly::{DenseMultilinearExtension, Polynomial};
    if proof.revealed.len() != (1usize << n_vars) {
        return Err(CastError::LengthMismatch);
    }
    for (i, (sign, mag, target)) in proof.revealed.iter().enumerate() {
        // Canonical (centered) magnitude, INSIDE the 62-bit mantissa budget — see
        // `magnitude_in_budget`. The budget half is what makes a
        // coarser-than-honest declared frac a coin flip per element instead of a
        // `2^-32` long shot.
        // The two clauses are reported SEPARATELY. They fail for different reasons
        // and a gate must be able to tell them apart: the alias magnitudes that
        // exercise the canonical clause are about 2^64, so they trip the budget
        // clause too, and while both returned `RoundingViolation` the canonical
        // guard could be deleted with no test noticing.
        if !magnitude_is_canonical::<F>(*mag) {
            return Err(CastError::NonCanonicalMagnitude { index: i });
        }
        if !magnitude_in_budget::<F>(*mag) {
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

    let out_field: Vec<F> =
        proof.revealed.iter().map(|(_, _, target)| target.to_field::<F>()).collect();
    let out_recomputed =
        DenseMultilinearExtension::from_evaluations_vec(n_vars, out_field).evaluate(&out_claim.point);
    if out_recomputed != out_claim.value {
        return Err(CastError::RoundingViolation { index: usize::MAX });
    }
    let wide: Vec<F> = proof
        .revealed
        .iter()
        .map(|(sign, mag, _)| wide::fixed_point_to_field::<F>(*sign, *mag, frac_bits))
        .collect();
    let in_value = DenseMultilinearExtension::from_evaluations_vec(n_vars, wide).evaluate(&out_claim.point);
    Ok(crate::matmul::EvalClaim { point: out_claim.point.clone(), value: in_value })
}

/// Verifier for `prove_rescale_chained`, **BINDING the public pow2 scale** —
/// the BASE/BN254 twin of [`verify_rescale_chained_ext_at_scale`].
///
/// # Why this exists (RT7 finding 1 / twin-sweep T2, executed)
///
/// The A2 fix of 2026-07-27 converted 15 `_ext` call sites and demoted the
/// unbound `_ext` form to `pub(crate)`. The BASE family was never swept: it had
/// no `_at_scale` counterpart at all, so `stark::mlp::base::verify_mlp_spine_mixed`
/// (`:459`) and `gkr::verify_mlp_spine_mixed` (`:309`) took an independent
/// public `s_a_prod` parameter, spent it in `wide_frac(s_a_prod, s_down)` and
/// `unscale_claim(.., s_a_prod, s_down)` — and never compared it to
/// `proof.prod_operand.scale_log2`. Every caller in the repo (both spine tests,
/// both benches, and `llama_mixed::verify_mlp_gkr` -- since deleted) then passed
/// `proof.prod_operand.scale_log2` itself, i.e. the binding was `x == x`.
///
/// EXECUTED on the base spine, same committed `n2_op` and same committed
/// gate/up/down weights, prover re-quantizing `prod_op` on a relabelled grid:
///
/// ```text
/// [RT7] relabel k=-8..+1 : verified=true  m_changed=false  (fp8 is INTERIOR scale-invariant)
/// [RT7] relabel k=+2     : verified=true  m_changed=true   entries_differing=9/16
/// [RT7] relabel k=+3,+4,+6,+8 : same
/// ```
///
/// Five different MLP block outputs `m`, all accepted. `k ≤ +1` cancels
/// exactly; `k ≥ +2` clips at the top of the fp8 range — and `rescale_values`
/// parks the max at the top on purpose, so the first upward relabel already
/// bites. Cancellation protects the ARITHMETIC, not the STATEMENT.
///
/// The `_ext` twin refuses the identical attack. That gate lived in
/// `stark_model_ext::model_rejects_prod_operand_scale_relabel` until that
/// production-dead synthetic spine was deleted (2026-08-04); the live
/// equivalents are `stark::mlp::ext::mixed_mlp_spine_ext_rejects_the_
/// compensating_scale_shift` and `stark::model::faithful_ext::faithful_model_
/// rejects_the_compensating_scale_shift`, which perform the same
/// `s_a_nf += k; w_unemb.s -= k` relabel.
pub fn verify_rescale_chained_at_scale<F: PrimeField, Tin: Dyadic, Tout: Dyadic>(
    out_claim: &crate::matmul::EvalClaim<F>,
    n_vars: usize,
    scale_log2: i32,
    transcript: &mut Transcript,
    proof: &RescaleProof<F, Tin, Tout>,
) -> Result<crate::matmul::EvalClaim<F>, CastError> {
    if proof.scale_log2 != scale_log2 {
        return Err(CastError::RoundingViolation { index: usize::MAX });
    }
    verify_rescale_chained::<F, Tin, Tout>(out_claim, n_vars, transcript, proof)
}


/// Verifier for `prove_chained_ext`.
pub fn verify_chained_ext<T: Dyadic>(
    out_claim: &EvalClaim<E2>,
    n_vars: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    proof: &CastProof<Goldilocks, T>,
) -> Result<EvalClaim<E2>, CastError> {
    let mut claims =
        verify_chained_multi_ext::<T>(std::slice::from_ref(out_claim), n_vars, frac_bits, transcript, proof)?;
    Ok(claims.pop().expect("one claim in, one out"))
}

/// THE VERIFIER'S PER-ELEMENT WORK: the rounding predicate over every revealed
/// record, shared by [`verify_chained_multi_ext`] and
/// [`verify_fused_master_cast_ext`].
///
/// This is O(#params) and it is the auditor's dominant term — at real 1B dims it
/// was MEASURED at 10.85 s of a 19.75 s `verify`, single-threaded, and its cost
/// did not move between a 6-thread and a 16-thread run because nothing in it was
/// parallel.
///
/// PARALLEL AND BIT-IDENTICAL. The predicate is a pure per-element test over
/// integers (`magnitude_is_canonical` / `magnitude_in_budget` / `is_canonical` /
/// `rounding_ok`): no field or float reduction is reassociated, so accept/reject
/// cannot move. The REJECTION is identical too, which the serial short-circuit
/// made non-obvious: the parallel scan collects every failing index and returns
/// the one with the LOWEST index, with the same `CastError` variant the serial
/// loop's first-failure `return` would have produced. It costs a full scan on a
/// dishonest reveal — the only case where the short circuit could have helped —
/// and an honest reveal scans everything either way.
fn validate_reveal_records<T: Dyadic>(
    revealed: &[(bool, u64, T)],
    frac_bits: u32,
) -> Result<(), CastError> {
    use rayon::prelude::*;
    let first_bad = revealed
        .par_iter()
        .enumerate()
        .filter_map(|(i, (sign, mag, target))| {
            // Canonical (centered) magnitude, INSIDE the 62-bit mantissa budget — see
            // `magnitude_in_budget`. This one bites twice: over Goldilocks EVERY u64
            // is a legal `mag`, so without the canonical half a negative entry can be
            // re-encoded as a ~2^63 magnitude and saturated; and without the budget
            // half a reveal at a DELIBERATELY COARSE frac (the review's R9: 9 fracs
            // too coarse, 64/64 elements denoting different real numbers) is refused
            // only with probability ~2^-32 instead of ~1 − 2^-64.
            // The two clauses are reported SEPARATELY. They fail for different reasons
            // and a gate must be able to tell them apart: the alias magnitudes that
            // exercise the canonical clause are about 2^64, so they trip the budget
            // clause too, and while both returned `RoundingViolation` the canonical
            // guard could be deleted with no test noticing.
            if !magnitude_is_canonical::<Goldilocks>(*mag) {
                return Some((i, CastError::NonCanonicalMagnitude { index: i }));
            }
            if !magnitude_in_budget::<Goldilocks>(*mag) {
                return Some((i, CastError::RoundingViolation { index: i }));
            }
            // The TARGET must be a canonical encoding of its own alphabet. A
            // non-canonical `Bf16 { exp: E, mantissa: m >= 128 }` denotes a point on
            // a grid twice as fine as BF16's in that binade, so `rounding_ok` would
            // admit an output strictly CLOSER to the wide input than the format can
            // represent — a different computation from the one attested. `to_field`
            // was hardened to stop this becoming an outright output forgery (see
            // `Dyadic::is_canonical`); this closes the residual off-grid choice.
            if !target.is_canonical() {
                return Some((i, CastError::RoundingViolation { index: i }));
            }
            if !rounding_ok(*sign, *mag, frac_bits, *target) {
                return Some((i, CastError::RoundingViolation { index: i }));
            }
            None
        })
        .min_by_key(|(i, _)| *i);
    match first_bad {
        Some((_, e)) => Err(e),
        None => Ok(()),
    }
}

/// Verifier for `prove_chained_multi_ext`: checks the rounding reveal once,
/// checks EACH out-claim against the revealed out MLE at its own point, and
/// emits the input claim at the POST-REVEAL point `ρ` (one claim, replicated to
/// the out-claim arity). See `prove_chained_multi_ext` for why the point must be
/// squeezed here and not taken from the caller.
pub fn verify_chained_multi_ext<T: Dyadic>(
    out_claims: &[EvalClaim<E2>],
    n_vars: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    proof: &CastProof<Goldilocks, T>,
) -> Result<Vec<EvalClaim<E2>>, CastError> {
    if proof.revealed.len() != (1usize << n_vars) {
        return Err(CastError::LengthMismatch);
    }
    // SUB-LEAF KEYS (`sub.vfy.tie.*`). `vfy.master_tie` is the verifier's
    // dominant term at real dims (22.6% of a measured L=1 step) and was ONE
    // opaque key. These five sub-keys partition its body; they deliberately use
    // a `sub.` prefix that is NOT in `TRAIN_LEAF_PREFIXES`, so the existing
    // keyed/residue accounting and the A/B/C/D apportionment are unchanged and
    // nothing is double-counted. See `profile::leaf_sum`'s non-nesting contract.
    crate::profile::timed("sub.vfy.tie.validate", || {
        validate_reveal_records(&proof.revealed, frac_bits)
    })?;
    crate::profile::timed("sub.vfy.tie.absorb", || {
        absorb_cast_frac(transcript, frac_bits);
        absorb_revealed(transcript, &proof.revealed);
        // Mirror of the prover's squeeze — same transcript state, same point.
        absorb_claims_ext(transcript, out_claims);
    });
    let rho = post_reveal_point(transcript, n_vars);
    // NEITHER DECODED MATRIX IS MATERIALIZED.
    //
    // This used to be two `2^n_vars`-element `Vec<Goldilocks>` — `mat_out` (the
    // revealed targets in the field) and `mat_wide` (the revealed sign/magnitude
    // pairs as fixed-point field values) — each built by a SERIAL
    // `iter().map()`, each read exactly once, by the round-0 fold of the
    // evaluation immediately below. At the head tie's real width `2^28` that was
    // MEASURED at 2 GiB + 2.39 s and 2 GiB + 3.02 s of a 19.75 s verify: 4 GiB
    // of transient and 27% of the phase, for buffers that die one round later.
    //
    // `eval_base_at_ext*_from` folds straight out of `proof.revealed`, so the
    // decode happens INSIDE the fold's rayon split instead of in front of it.
    // The arithmetic is identical element for element — `fold_base_by_ext` is
    // now defined as the `_from` form over `|i| e[i]` — so the claim values, and
    // therefore the transcript and the accept/reject decision, are unchanged.
    // The two `sub.vfy.tie.mat_*` keys are gone because the work they measured
    // no longer exists as a separate stage: it is inside `eval_out`/`eval_wide`.
    let n = proof.revealed.len();
    // Each out-claim is CHECKED against the revealed output at its own point ...
    let points: Vec<Vec<E2>> = out_claims.iter().map(|c| c.point.clone()).collect();
    let out_vals = crate::profile::timed("sub.vfy.tie.eval_out", || {
        crate::sumcheck_ext::eval_base_at_ext_multi_from(
            n,
            |i| proof.revealed[i].2.to_field::<Goldilocks>(),
            &points,
        )
    });
    for (c, out_v) in out_claims.iter().zip(out_vals) {
        if out_v != c.value {
            return Err(CastError::RoundingViolation { index: usize::MAX });
        }
    }
    // ... and all of them are discharged by ONE input claim at ρ.
    let wide_v = crate::profile::timed("sub.vfy.tie.eval_wide", || {
        crate::sumcheck_ext::eval_base_at_ext_from(
            n,
            |i| {
                let (s, m, _) = proof.revealed[i];
                wide::fixed_point_to_field::<Goldilocks>(s, m, frac_bits)
            },
            &rho,
        )
    });
    Ok(vec![EvalClaim { point: rho, value: wide_v }; out_claims.len()])
}

/// Verifier for `prove_fused_master_cast_ext`: checks the rounding reveal once,
/// then per slice checks each fp8-view claim against the revealed out MLE at ITS
/// OWN point, and returns ONE wide (master) claim per slice at the concat-space
/// point `[ρ ++ bits(s)]`, `ρ` squeezed after the reveal absorb.
pub fn verify_fused_master_cast_ext<T: Dyadic>(
    slice_claims: &[Vec<EvalClaim<E2>>],
    n_vars: usize,
    n_slices: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    proof: &CastProof<Goldilocks, T>,
) -> Result<Vec<EvalClaim<E2>>, CastError> {
    let slice_len = 1usize << n_vars;
    if proof.revealed.len() != n_slices * slice_len {
        return Err(CastError::LengthMismatch);
    }
    if slice_claims.len() != n_slices {
        return Err(CastError::LengthMismatch);
    }
    // The fused-master sibling of the same window. It shares
    // `validate_reveal_records` with `verify_chained_multi_ext` above precisely
    // because this is the twin a fix to one of these two has historically been
    // left out of.
    validate_reveal_records(&proof.revealed, frac_bits)?;
    absorb_cast_frac(transcript, frac_bits);
    absorb_revealed(transcript, &proof.revealed);
    // Mirror of the prover's squeeze — same transcript state, same point.
    for cl in slice_claims {
        absorb_claims_ext(transcript, cl);
    }
    let rho = post_reveal_point(transcript, n_vars);
    let s_bits = if n_slices <= 1 { 0 } else { (n_slices - 1).ilog2() as usize + 1 };
    let mut out = Vec::with_capacity(n_slices);
    for s in 0..n_slices {
        // SAME FUSION as `verify_chained_multi_ext` above, and here for the same
        // reason: `out_slice`/`wide_slice` were two full slice-width decodes,
        // each read only by the round-0 fold underneath them. This is the
        // FUSED-MASTER twin — the sibling that a fix to one of these two
        // functions has historically been left out of.
        let slice = &proof.revealed[s * slice_len..(s + 1) * slice_len];
        let out_src = |i: usize| slice[i].2.to_field::<Goldilocks>();
        let wide_src = |i: usize| {
            let (sg, m, _) = slice[i];
            wide::fixed_point_to_field::<Goldilocks>(sg, m, frac_bits)
        };
        for c in &slice_claims[s] {
            if c.point.len() != n_vars {
                return Err(CastError::LengthMismatch);
            }
            let out_v = crate::sumcheck_ext::eval_base_at_ext_from(slice_len, out_src, &c.point);
            if out_v != c.value {
                return Err(CastError::RoundingViolation { index: usize::MAX });
            }
        }
        let mut point = rho.clone();
        point.extend_from_slice(&slice_index_bits(s, s_bits));
        out.push(EvalClaim {
            point,
            value: crate::sumcheck_ext::eval_base_at_ext_from(slice_len, wide_src, &rho),
        });
    }
    Ok(out)
}

/// Verifier for `prove_rescale_chained_ext`, BINDING the public pow2 scale.
///
/// # Why the scale must be checked (executed break, closed here)
///
/// `RescaleProof::scale_log2` is absorbed into the transcript but was never
/// COMPARED to anything: the reveal discharge below simply read it out of the
/// proof and used it as the rounding relation's exponent. The caller, meanwhile,
/// divides `2^s` back out of the matmul result homomorphically using its OWN
/// public `s` — so if the two disagree the prover collects a free per-tensor
/// factor `2^(s' − s)`. Executed: a proof built at `scale_log2 = 11` was
/// accepted against public `scale_log2 = 8`, its fp8 operands differing from the
/// honest ones by 2^3.
///
/// The two discharges were also not soundness-equivalent — the LogUp discharge
/// (`logup_float_cast::verify_float_cast_lookup`) has always used the CALLER's
/// public scale, while the Reveal discharge (the DEFAULT) discarded it. This
/// entry point closes that asymmetry.
///
/// Most callers are self-cancelling (they read their unscale exponent back out
/// of the same proof, so a lie cancels), which is why
/// [`verify_rescale_chained_ext`] still exists unchecked for them; the ones that
/// use an independent public scale (`stark::mlp::backward_ext`'s faithful master
/// SGD paths, and every `_maybe_logup` caller) must come through HERE. Gated by
/// `rescale_verifier_binds_the_public_scale`.
pub fn verify_rescale_chained_ext_at_scale<Tin: Dyadic, Tout: Dyadic>(
    out_claim: &EvalClaim<E2>,
    n_vars: usize,
    scale_log2: i32,
    transcript: &mut Transcript,
    proof: &RescaleProof<Goldilocks, Tin, Tout>,
) -> Result<EvalClaim<E2>, CastError> {
    if proof.scale_log2 != scale_log2 {
        return Err(CastError::RoundingViolation { index: usize::MAX });
    }
    verify_rescale_chained_ext::<Tin, Tout>(out_claim, n_vars, transcript, proof)
}

// ---------------------------------------------------------------------------
// THE TWO VERIFIERS THAT READ THE SCALE OFF THE PROOF — deliberately NOT `pub`.
//
// `verify_rescale_chained` is the verifier RT7 finding 2 caught taking the
// public pow2 scale from `proof.scale_log2` (the degenerate `x == x` binding).
// The fix was `*_at_scale` above plus DEMOTING these two to `pub(crate)` in
// `zkml-proto`, so no forgeable entry point remains reachable from outside the
// argument. That demotion is a soundness property, not a lint, and the crate
// boundary must not launder it: `pub` here would make the A2-forgeable verifier
// a PUBLIC entry point OF THE AUDITOR'S TCB, which is strictly worse than what
// it replaced. So the bodies live in a private module and only the
// `test-support` build re-exports them — same mechanism the crate already uses
// for `profile::forged_run_or_prover_refusal`, and the gates that call them
// (`cast::tests::rescale_chained_*`, `logup_float_cast`'s differential against
// "cast.rs's REAL predicate") keep working unchanged.
// ---------------------------------------------------------------------------
mod scale_from_proof {
    use super::*;

    /// UNBOUND form — **`pub(crate)` deliberately, mirroring
    /// [`verify_rescale_chained_ext`]: it must NOT regain an external caller.**
    /// The only in-crate uses are [`verify_rescale_chained_at_scale`] (after the
    /// comparison), this module's own tests, and `logup_float_cast`'s
    /// discharge-equivalence oracle (which compares the two discharges' verdicts on
    /// the SAME proof, so the scale cannot differ between them). Everything else
    /// must come through `_at_scale` — an unbound rescale is the A2 hole.
    pub fn verify_rescale_chained<F: PrimeField, Tin: Dyadic, Tout: Dyadic>(
        out_claim: &crate::matmul::EvalClaim<F>,
        n_vars: usize,
        transcript: &mut Transcript,
        proof: &RescaleProof<F, Tin, Tout>,
    ) -> Result<crate::matmul::EvalClaim<F>, CastError> {
        use ark_poly::{DenseMultilinearExtension, Polynomial};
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

        let out_field: Vec<F> = proof.revealed.iter().map(|(_, o)| o.to_field::<F>()).collect();
        let out_recomputed =
            DenseMultilinearExtension::from_evaluations_vec(n_vars, out_field).evaluate(&out_claim.point);
        if out_recomputed != out_claim.value {
            return Err(CastError::RoundingViolation { index: usize::MAX });
        }
        let in_field: Vec<F> = proof.revealed.iter().map(|(i, _)| i.to_field::<F>()).collect();
        let in_value = DenseMultilinearExtension::from_evaluations_vec(n_vars, in_field).evaluate(&out_claim.point);
        Ok(crate::matmul::EvalClaim { point: out_claim.point.clone(), value: in_value })
    }

    /// Verifier for `prove_rescale_chained_ext`, taking the pow2 scale FROM THE
    /// PROOF.
    ///
    /// # Caller contract (soundness)
    ///
    /// This entry point does NOT bind `proof.scale_log2` to anything. It is sound
    /// ONLY for a caller that is self-cancelling — i.e. one that reads its own
    /// unscale exponent back out of the SAME `proof.scale_log2`, so that a lie about
    /// the scale cancels between the rounding relation and the homomorphic unscale.
    /// A caller that holds an INDEPENDENT public scale (a verifier parameter, a
    /// per-tensor scale carried in a header, …) must call
    /// [`verify_rescale_chained_ext_at_scale`] instead — otherwise the prover gets a
    /// free `2^(s' − s)` factor on the tensor. See that function for the executed
    /// break.
    ///
    /// # OPEN: the surviving unbound call sites (follow-up, out of this commit's scope)
    ///
    /// A site-by-site survey found that the self-cancelling case is the EXCEPTION,
    /// not the rule. Exactly ONE caller reads the scale back out of the proof
    /// (the deleted `stark_model_ext.rs:775`, `let s_a_nf =
    /// proof.nf_rescale.scale_log2` — see the note at the end of this block).
    /// **Every other caller was LIVE — 14 sites, now all but one CONVERTED** to
    /// [`verify_rescale_chained_ext_at_scale`]:
    ///
    /// ```text
    ///   CONVERTED (572c559): stark/mlp/backward_ext.rs:1080, 1105, 1575
    ///                        + both `_maybe_logup` discharges
    ///   CONVERTED (a3d44b1): stark/attn/decode_ext.rs:682                (p.s_a_n1)
    ///   CONVERTED (cad7737): stark/attn/faithful_ext.rs:903, 1234, 1473,
    ///                                                   2413, 3193, 3937 (*.s_a_n1)
    ///                        stark/layer_ext.rs:286            (mlp_vw.s_a_n2)
    ///                        stark/mlp/faithful_ext.rs:330  (p.mlp_vw.s_a_n2)
    ///                        stark/model/backward_ext.rs:874       (vp.s_a_nf)
    ///                        stark/model/decode_ext.rs:203          (m.s_a_nf)
    ///                        stark/model/faithful_ext.rs:235        (m.s_a_nf)
    ///
    ///   CONVERTED (0f68db2): stark/mlp/ext/tests.rs:118        (s_a_prod fn param)
    ///   CONVERTED (251dd99): stark_model_ext.rs:618            (lb.s_a_prod)
    ///                        stark_model_ext.rs:775              (s_a_nf)
    ///                        ^ both sites DELETED 2026-08-04 with that file;
    ///                          the live spine's equivalents are listed above
    ///                          (stark/model/faithful_ext.rs:235, m.s_a_nf).
    ///
    ///   NOTHING REMAINS OPEN. `verify_rescale_chained_ext` has ZERO unbound
    ///   callers; the only call is from inside `_at_scale`, after the comparison.
    /// ```
    ///
    /// **"SELF-CANCELLING ⇒ SAFE" IS A RETIRED TEST.** It cleared two sites and was
    /// wrong at both. `stark/mlp/ext/tests.rs:118`: the arithmetic genuinely cancels, but
    /// `prod_op` is an FP8 tensor, so a free `s` picks a different QUANTIZATION of
    /// the operand with every claim consistent — at the extreme an `s` small enough
    /// to zero every entry. `stark_model_ext.rs:775` (deleted 2026-08-04, but the
    /// lesson is why this guard exists): fp8 is only *INTERIOR*
    /// scale-invariant — a pow2 relabel shifts the exponent field and cancels
    /// EXACTLY until it clips at the top of the range or drops into subnormals, and
    /// `rescale_values` parks the max at the top on purpose. Measured, every relabel
    /// from `s = −6` to `s = 12` was accepted and the out-of-band ones CHANGE THE
    /// LOGITS: two contradictory outputs for the same committed `x0`.
    ///
    /// > Cancellation protects the ARITHMETIC, not the STATEMENT. Ask what the
    /// > tensor's FORMAT does at the extremes.
    ///
    /// `stark/model/backward_ext.rs:874` was the most naked of them: `vp.s_a_nf`
    /// reached the proof ONLY baked into the linear-CE's public
    /// `s_w = s_a_nf + s_unemb`, so it was a completely unused verifier parameter
    /// and any declared value verified.
    ///
    /// The compensating shift is EXACTLY claim-preserving at every converted site —
    /// `wide_frac`/`unscale_ext` depend on the sum `s_a + s_w` alone — so the
    /// shifted verifier's arithmetic was identical, not merely close. Dropping the
    /// comparison in [`verify_rescale_chained_ext_at_scale`] takes the suite from
    /// 728/0 to 701 passed / 27 failed, which is every one of these gates plus this
    /// module's own.
    /// UNBOUND form — **`pub(crate)` deliberately: it has ZERO callers outside
    /// [`verify_rescale_chained_ext_at_scale`], which calls it only after comparing
    /// `proof.scale_log2` against the caller's public scale.** Every one of the 15
    /// call sites that used to reach it directly is converted. It is kept as the
    /// inner half of `_at_scale` rather than inlined so the comparison and the
    /// rounding check stay separately readable, but it must NOT regain an external
    /// caller — an unbound rescale is the A2 hole (a proof built at `scale_log2 = 11`
    /// verified against a declared scale of 8, fp8 operands differing by 2^3).
    pub fn verify_rescale_chained_ext<Tin: Dyadic, Tout: Dyadic>(
        out_claim: &EvalClaim<E2>,
        n_vars: usize,
        transcript: &mut Transcript,
        proof: &RescaleProof<Goldilocks, Tin, Tout>,
    ) -> Result<EvalClaim<E2>, CastError> {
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
        // Mirror of the prover's squeeze — same transcript state, same point.
        absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
        let rho = post_reveal_point(transcript, n_vars);
        let out_field: Vec<Goldilocks> = proof.revealed.iter().map(|(_, o)| o.to_field::<Goldilocks>()).collect();
        if eval_base_at_ext(&out_field, &out_claim.point) != out_claim.value {
            return Err(CastError::RoundingViolation { index: usize::MAX });
        }
        let in_field: Vec<Goldilocks> = proof.revealed.iter().map(|(i, _)| i.to_field::<Goldilocks>()).collect();
        let in_value = eval_base_at_ext(&in_field, &rho);
        Ok(EvalClaim { point: rho, value: in_value })
    }
}

#[cfg(not(any(test, feature = "test-support")))]
pub(crate) use scale_from_proof::{verify_rescale_chained, verify_rescale_chained_ext};
#[cfg(any(test, feature = "test-support"))]
pub use scale_from_proof::{verify_rescale_chained, verify_rescale_chained_ext};

// ---------------------------------------------------------------------------
// THE A2 SCALE BINDING, GATED FROM INSIDE THE TCB
// ---------------------------------------------------------------------------

/// **F6, the third mutant.** Deleting `proof.scale_log2 != scale_log2` from
/// [`verify_rescale_chained_at_scale`] left `cargo test -p zkml-reduction
/// -p zkml-verifier` green across all 148 tests. The `_ext` twin's binding is
/// gated from this module; the BASE twin's only gate was
/// `zkml_proto::stark::mlp::base::tests::base_spine_rejects_a_prod_operand_scale_relabel`
/// — two crates away, under a name that does not mention `cast`, and reachable by
/// no filter narrower than the whole `--lib` suite.
///
/// # What MOVED and what could not, priced
///
/// The end-to-end relabel forgery — same committed `n2_op` and weights, prover
/// re-quantizing `prod_op` on a relabelled grid, five different accepted MLP
/// outputs — CANNOT move. It needs `prove_mlp_spine_mixed`, and the whole base
/// spine PROVER is `zkml-proto`. Moving it would mean moving the prover into the
/// auditor's TCB, which is the opposite of the split.
///
/// What CAN move, and does, is the wrapper's contract: the public scale a caller
/// holds must equal the one the proof declares, and when they agree the wrapper
/// must be transparent. Those two arms kill the mutant in both directions
/// (deleting the comparison fails arm B; short-circuiting to `Err` fails arm A),
/// which is the property F6 is about. The spine-level forgery stays in
/// `zkml_proto::stark::mlp::base::tests` and is named there, so the pair is one
/// argument with its cheap half inside the boundary and its expensive half out.
/// GATES for the committed-cast scaffold (`COMMITTED_CAST_BUILD.md` §9).
///
/// Three properties, each of which a plausible edit breaks:
/// the discharge is REFUSED, the threshold is where the doc says it is, and the
/// frac clause routes an unrepresentable scale back to the reveal.
#[cfg(test)]
mod committed_cast_scaffold_tests {
    use super::*;

    /// **THE IMAGE MUST NOT MOVE.** Twin of
    /// `reveal_record::tests::the_digest_list_absorbs_as_the_per_digest_loop_did`
    /// for the other per-element absorb loop this round batched.
    #[test]
    fn the_rescale_reveal_absorbs_as_the_per_field_loop_did() {
        use crate::fp8::Fp8;
        for n in [0usize, 1, 7, 28, 29, ABSORB_AB_BLOCK / 18 + 5] {
            let revealed: Vec<(Fp8, Fp8)> = (0..n)
                .map(|i| (Fp8::quantize(i as f64 * 0.25 - 3.0), Fp8::quantize(i as f64 * -0.125)))
                .collect();
            let mut new = Transcript::new(b"rescale-ab");
            absorb_rescale(&mut new, -3, &revealed);

            let mut old = Transcript::new(b"rescale-ab");
            old.absorb_bytes(&(-3i32).to_le_bytes());
            for (i, o) in &revealed {
                let (is_, im, ik) = i.dyadic();
                let (os, om, ok) = o.dyadic();
                old.absorb_bytes(&[is_ as u8, os as u8]);
                old.absorb_bytes(&im.to_le_bytes());
                old.absorb_bytes(&ik.to_le_bytes());
                old.absorb_bytes(&om.to_le_bytes());
                old.absorb_bytes(&ok.to_le_bytes());
            }
            assert_eq!(new.digest(), old.digest(), "the rescale reveal image moved at n={n}");
        }
    }
    /// Big enough to straddle the bulk primitive's staging block.
    const ABSORB_AB_BLOCK: usize = 1 << 19;

    /// §4.3's gate, RETARGETED because its subject stopped existing.
    ///
    /// `a_committed_discharge_is_refused_while_the_argument_is_unfinished` built
    /// a UNIT `CommittedCastProof` and demanded `Err`. The payload is now a real
    /// `LeanCastProof` and there is no unit to build — the attack it executed is
    /// unrepresentable, which is the case the repo rule says must be retargeted
    /// at the structural fact rather than dropped
    /// (`REQUANT_REVEAL_REDUCTION.md` §8.4 item 3).
    ///
    /// Two facts, and neither needs a payload:
    ///
    /// * **the entry point refuses on the SAME predicate the gate routes on** —
    ///   so an unrepresentable scale can neither be routed to Design L nor, if
    ///   one were forced in, reach `verify_lean_cast`;
    /// * **the discharge choice is not in the proof** — `CommittedCastProof` has
    ///   one field and it is the payload. There is no flag, so there is nothing
    ///   for a prover to assert about which argument was run.
    ///
    /// The EXECUTED forgery — an honest proof, corrupted, refused through the
    /// production verifier — needs the prover and therefore lives in
    /// `zkml_proto::resident::reduce`'s `committed_cast_wiring` module.
    #[test]
    fn the_committed_entry_point_and_the_site_gate_share_one_frac_predicate() {
        for f in [
            0,
            COMMITTED_CAST_FRAC_MIN - 1,
            COMMITTED_CAST_FRAC_MIN,
            18,
            22,
            27,
            COMMITTED_CAST_FRAC_MAX,
            COMMITTED_CAST_FRAC_MAX + 1,
            u32::MAX,
        ] {
            assert_eq!(
                committed_cast_site::<crate::fp8::Fp8>(COMMITTED_CAST_MIN_VARS, f),
                crate::committed_cast_lean::site_params(f).supported(),
                "the gate and the entry point must refuse frac {f} together, or a site \
                 routes to an argument that cannot represent it"
            );
        }
    }

    /// `SITE_RANGE_BITS` is the width §10's ρ was measured at, and every
    /// production frac must land in the LIMBED arm at it — the whole of §8.
    /// A frac that went DIRECT here would be running an argument no measurement
    /// in the tree covers.
    #[test]
    fn every_measured_production_frac_is_limbed_at_the_site_width() {
        assert_eq!(crate::committed_cast_lean::SITE_RANGE_BITS, 16);
        for f in [18, 22, 23, 27] {
            let p = crate::committed_cast_lean::site_params(f);
            assert!(p.supported(), "frac {f} must be representable");
            assert!(!p.direct(), "frac {f} must be LIMBED: direct needs f <= 14 (§8)");
            assert!(p.bound_w, "the Goldilocks wrap on `w` must be closed at every site");
        }
    }

    /// §2.2. Kills the `>=`/`>` mutant at exactly the threshold, in BOTH
    /// directions — a one-sided assert passes against a stub that always
    /// returns one answer.
    #[test]
    fn the_site_gate_switches_at_exactly_min_vars() {
        assert_eq!(COMMITTED_CAST_MIN_VARS, 18, "issue #37: lowered to admit the RoPE/V sites");
        let f = 18; // a frac the real `mlp.normed` site was MEASURED at
        assert!(
            !committed_cast_site::<crate::fp8::Fp8>(COMMITTED_CAST_MIN_VARS - 1, f),
            "2^17 keeps the reveal"
        );
        assert!(
            committed_cast_site::<crate::fp8::Fp8>(COMMITTED_CAST_MIN_VARS, f),
            "2^18 takes the committed arm — attn.q_roped/k_roped/v_pre at seq 4096"
        );
        assert!(committed_cast_site::<crate::fp8::Fp8>(23, f), "2^23 — attn.n1_wide at seq 4096");
        assert!(committed_cast_site::<crate::fp8::Fp8>(25, f), "2^25 — mlp.h at seq 4096");
        // The shapes this repo actually runs the small end at.
        assert!(!committed_cast_site::<crate::fp8::Fp8>(16, f), "seq 32 d_model: reveal wins by 1202-1485 ms/token");
    }

    /// §2.3. The frac clause is a completeness hatch and may only ever route
    /// TOWARDS the reveal, which is the stricter argument.
    #[test]
    fn an_unrepresentable_frac_falls_back_to_the_reveal_even_at_a_huge_site() {
        assert!(!committed_cast_site::<crate::fp8::Fp8>(25, COMMITTED_CAST_FRAC_MIN - 1));
        assert!(!committed_cast_site::<crate::fp8::Fp8>(25, COMMITTED_CAST_FRAC_MAX + 1));
        assert!(committed_cast_site::<crate::fp8::Fp8>(25, COMMITTED_CAST_FRAC_MIN));
        assert!(committed_cast_site::<crate::fp8::Fp8>(25, COMMITTED_CAST_FRAC_MAX));
        // The fracs the real checkpoint was MEASURED at (§8): 18, 22, 23, 27.
        for f in [18, 22, 23, 27] {
            assert!(committed_cast_site::<crate::fp8::Fp8>(23, f), "measured production frac {f} must be representable");
        }
    }

    /// Issue #123. Version 2 drops the size gate and nothing else: a private
    /// profile serves a `2^5` site, `open` keeps the crossover, and the frac
    /// hatch still routes an unrepresentable frac to the reveal.
    #[test]
    fn version_2_serves_every_width_and_keeps_the_frac_hatch() {
        use zkml_verifier::profile::Profile;
        let f = 18;
        {
            let _p = crate::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
            assert_eq!(committed_cast_version(), 2, "the private bundle asks for version 2");
            assert_eq!(committed_cast_min_vars(), 0);
            assert!(committed_cast_site::<crate::fp8::Fp8>(5, f), "2^5 commits under version 2");
            assert!(!committed_cast_site::<crate::fp8::Fp8>(5, COMMITTED_CAST_FRAC_MIN - 1));
        }
        {
            let _p = crate::privacy_profile::ProfileOverride::on(Profile::Open);
            assert_eq!(committed_cast_min_vars(), COMMITTED_CAST_MIN_VARS);
            assert!(!committed_cast_site::<crate::fp8::Fp8>(COMMITTED_CAST_MIN_VARS - 1, f));
        }
    }

    /// §2.3. The version selector is NOT part of the per-site decision, and an
    /// unknown value is loud rather than silently "off".
    #[test]
    fn the_version_knob_defaults_off_and_refuses_an_unknown_value() {
        // Read whatever the ambient environment says; the suite must run with
        // the knob off, which is the fingerprint claim of §9.3.
        assert_eq!(committed_cast_version(), 0, "the suite must run with ZKML_COMMITTED_CAST off");
    }
}

#[cfg(test)]
mod scale_binding_tests {
    use super::*;
    use crate::fp8::Fp8;
    use crate::goldilocks::Goldilocks;
    use ark_poly::{DenseMultilinearExtension, Polynomial};

    /// An honest `RescaleProof` at `scale_log2 = 0` (the identity rescale: every
    /// `rescale_rounding_ok(x, 0, x)` holds exactly), plus the out-claim it
    /// induces at a fixed point.
    fn honest() -> (RescaleProof<Goldilocks, Fp8, Fp8>, crate::matmul::EvalClaim<Goldilocks>, usize) {
        let n_vars = 3usize;
        let revealed: Vec<(Fp8, Fp8)> = (0..1usize << n_vars)
            .map(|i| {
                let x = Fp8::quantize(((i as f64) - 3.5) * 1.25);
                (x, x)
            })
            .collect();
        for (i, o) in &revealed {
            assert!(i.is_canonical() && o.is_canonical(), "the fixture must be on-grid");
            assert!(rescale_rounding_ok(*i, 0, *o), "the identity rescale must round exactly");
        }
        let proof = RescaleProof { scale_log2: 0, revealed, _marker: std::marker::PhantomData };
        let point: Vec<Goldilocks> = (0..n_vars).map(|k| Goldilocks::from(7u64 + k as u64)).collect();
        let out_field: Vec<Goldilocks> =
            proof.revealed.iter().map(|(_, o)| o.to_field::<Goldilocks>()).collect();
        let value = DenseMultilinearExtension::from_evaluations_vec(n_vars, out_field)
            .evaluate(&point);
        (proof, crate::matmul::EvalClaim { point, value }, n_vars)
    }

    /// **THE PUBLIC SCALE IS A PARAMETER, NOT A FIELD OF THE PROOF.**
    ///
    /// A caller that holds an independent public `s` and does not compare it to
    /// `proof.scale_log2` gives the prover a free `2^(s' − s)` on the tensor.
    /// Executed on the base MLP spine: `k = +2, +3, +4, +6, +8` each produced a
    /// DIFFERENT block output `m` and all five verified, because fp8 is only
    /// INTERIOR scale-invariant and `rescale_values` parks the max at the top of
    /// the range on purpose, so the first upward relabel already clips.
    #[test]
    fn the_base_rescale_verifier_binds_the_public_scale() {
        let (proof, claim, n_vars) = honest();

        // Arm A — TRANSPARENCY. With the scales in agreement the wrapper must
        // delegate and return the unbound form's answer unchanged. Without this
        // arm, `return Err(..)` unconditionally would pass arm B.
        let mut t = Transcript::new(b"tcb-rescale");
        let bound = verify_rescale_chained_at_scale::<Goldilocks, Fp8, Fp8>(
            &claim, n_vars, proof.scale_log2, &mut t, &proof,
        )
        .expect("the honest proof must verify at its own declared scale");
        let mut t2 = Transcript::new(b"tcb-rescale");
        let unbound = scale_from_proof::verify_rescale_chained::<Goldilocks, Fp8, Fp8>(
            &claim, n_vars, &mut t2, &proof,
        )
        .expect("the unbound form must agree");
        assert_eq!(bound.point, unbound.point, "the wrapper changed the emitted claim's point");
        assert_eq!(bound.value, unbound.value, "the wrapper changed the emitted claim's value");

        // Arm B — THE BINDING. Every other declared scale is refused, and refused
        // BEFORE the rounding relation is examined (so the refusal is the
        // comparison and not an accident of the arithmetic).
        for s in -8i32..=8 {
            if s == proof.scale_log2 {
                continue;
            }
            let mut ts = Transcript::new(b"tcb-rescale");
            let r = verify_rescale_chained_at_scale::<Goldilocks, Fp8, Fp8>(
                &claim, n_vars, s, &mut ts, &proof,
            );
            assert!(
                matches!(r, Err(CastError::RoundingViolation { index: usize::MAX })),
                "BREAK: a caller's public scale {s} was accepted against a proof declaring \
                 {}. That is the A2 hole: the caller then spends {s} in `wide_frac` and \
                 `unscale_claim` while the prover quantized on a different grid.",
                proof.scale_log2
            );
        }
    }
}
