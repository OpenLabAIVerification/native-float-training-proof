//! A0 — the analytic scale combinators (`SCALE_THREADING_PLAN.md` §3, §8).
//!
//! A Goldilocks element encodes a real value as `±m·2^-f`. Today the forward
//! *searches* for `f` (`resident::model::faithful_inference::finest_dyadic_frac`); this
//! module is the replacement, and the reason is soundness rather than bits:
//!
//! > **CONFIRMED LIVE DEFECT** (`cast::declared_frac_gate`): the declared cast
//! > frac is a free prover parameter. The same field elements declared at frac 4
//! > instead of the dataflow's 9 denote `-480.0` instead of `0.00195` — five
//! > orders of magnitude and a sign flip — and the verifier ACCEPTS.
//!
//! The frac of every derived buffer is a deterministic function of the class-1
//! scales (§3), so the verifier can and must COMPUTE it rather than accept it.
//! These are those functions.
//!
//! # It does not buy bits, and the plan says so
//!
//! `mag_bits` already *includes* the frac, so "threading frees the budget for
//! magnitude" is wrong (§1): the search returns the *minimal* frac and hence the
//! *smallest* mantissa, and the analytic frac is an upper bound on it. Threading
//! alone makes the mantissa slightly LARGER. The headroom is all in part B
//! (bounding the magnitude). Part A is for soundness and determinism.
//!
//! # 62, never 63 or 64
//!
//! [`decode_at`] caps the mantissa at 62 bits. `wide::decompose_exact_dyadic`'s
//! own doc records that `>= 64` is a NO-OP over Goldilocks (every element has a
//! single-limb representative, so neither range test can fire) and that 63 is
//! vacuous too (the centered representative is at most `(p−1)/2 = 2^63 − 2^31`).
//! A cap that cannot fire is the defect class this whole file exists to kill.

use crate::dyadic::Dyadic;
use crate::goldilocks::Goldilocks;
use ark_ff::Zero;

type B = Goldilocks;

/// The number of fractional bits a buffer's field elements are scaled by:
/// element `x` denotes the real `±m·2^-f` where `f = Frac(..)`.
///
/// A newtype so a frac cannot be silently swapped with a length, a var count or
/// another frac — four of this repo's soundness defects were a wrong `u32`
/// reaching a scale parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Frac(pub u32);

impl Frac {
    pub const ZERO: Frac = Frac(0);
    #[inline]
    pub fn get(self) -> u32 {
        self.0
    }
}

/// The mantissa-bit budget. See the module doc: 62, never 63 or 64.
pub const MANTISSA_BITS: u32 = 62;

// ---------------------------------------------------------------------------
// Class-2 rules (SCALE_THREADING_PLAN.md §3). Each is the frac of the OUTPUT
// buffer given the fracs of the inputs. Verifier-computed; never read.
// ---------------------------------------------------------------------------

/// Matrix product `C = A·B`: every term is `a·b`, so the scales ADD.
#[inline]
pub fn mul(a: Frac, b: Frac) -> Frac {
    Frac(a.0 + b.0)
}

/// Elementwise product — the same rule as [`mul`]; named separately because the
/// call sites are not interchangeable and a mix-up is silent.
#[inline]
pub fn hadamard(a: Frac, b: Frac) -> Frac {
    Frac(a.0 + b.0)
}

/// `diag(r)·X` — a row scale is an elementwise product against a broadcast
/// column, so the scales add.
#[inline]
pub fn rowscale(x: Frac, r: Frac) -> Frac {
    Frac(x.0 + r.0)
}

/// [`mul`] for a frac the verifier reads off a statement: `None` past u32.
#[inline]
pub fn mul_checked(a: Frac, b: Frac) -> Option<Frac> {
    a.0.checked_add(b.0).map(Frac)
}

/// [`hadamard`] for a frac the verifier reads off a statement: `None` past u32.
#[inline]
pub fn hadamard_checked(a: Frac, b: Frac) -> Option<Frac> {
    a.0.checked_add(b.0).map(Frac)
}

/// [`rowscale`] for a frac the verifier reads off a statement: `None` past u32.
#[inline]
pub fn rowscale_checked(x: Frac, r: Frac) -> Option<Frac> {
    x.0.checked_add(r.0).map(Frac)
}

/// A table gather reproduces the table's own scale; the index carries none.
#[inline]
pub fn gather(table: Frac) -> Frac {
    table
}

/// A sum is only defined at a COMMON scale. Addends at different fracs must be
/// lifted to `max` first — returning the max here is what makes the lift
/// explicit at the call site instead of implicit in a mismatch.
#[inline]
pub fn sum(a: Frac, b: Frac) -> Frac {
    Frac(a.0.max(b.0))
}

/// `x·c + d` for a constant `c` at `Frac(c)`: the multiply adds scales (`d` must
/// already be lifted to the result's frac).
#[inline]
pub fn affine(x: Frac, c: Frac) -> Frac {
    Frac(x.0 + c.0)
}

/// The wide-exp argument emits INTEGER numerators — frac 0 by construction.
#[inline]
pub fn wide_exp_out() -> Frac {
    Frac::ZERO
}

/// The frac a cast to `T` produces: the site's DECLARED output frac, which is
/// class 1 and must not exceed the format's own grid floor ([`format_max`]).
/// Returns `None` when the declaration is out of range for `T` — a declaration
/// finer than the format can represent is exactly the confirmed defect.
#[inline]
pub fn cast_out<T: Dyadic>(declared: Frac) -> Option<Frac> {
    (declared.0 <= format_max::<T>().0).then_some(declared)
}

/// The finest frac the format `T` can represent — i.e. its grid floor. FP8 (e4m3)
/// bottoms out at `2^-9`, BF16 at `2^-21`.
pub fn format_max<T: Dyadic>() -> Frac {
    use std::any::TypeId;
    let t = TypeId::of::<T>();
    if t == TypeId::of::<crate::fp8::Fp8>() {
        Frac(9)
    } else if t == TypeId::of::<crate::bf16::Bf16>() {
        Frac(21)
    } else {
        // Unknown format: refuse to invent a bound rather than return a
        // permissive one. A too-large bound is a vacuous check.
        Frac(0)
    }
}

// ---------------------------------------------------------------------------
// The checked decode.
// ---------------------------------------------------------------------------

/// Why a buffer failed to decode at its analytic frac.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// Element `index` is not an exact dyadic at `frac` with a mantissa under
    /// [`MANTISSA_BITS`]. Either the frac is wrong for this dataflow, or the
    /// buffer's magnitude has outgrown the field at one shared scale (part B).
    NotRepresentable { index: usize, frac: u32 },
}

/// Decode every element at the ANALYTIC frac, or say which one refused.
///
/// This is the checked replacement for the search. It never asks "what frac
/// would make this work?" — it asserts the dataflow's answer and fails loudly.
pub fn decode_at(vals: &[B], f: Frac) -> Result<Vec<(bool, u64)>, DecodeError> {
    let p2 = crate::wide::pow2::<B>(f.0 as i32);
    let mut out = Vec::with_capacity(vals.len());
    for (i, &v) in vals.iter().enumerate() {
        match crate::wide::decompose_exact_dyadic_at::<B>(v, p2, MANTISSA_BITS) {
            Some(sm) => out.push(sm),
            None => return Err(DecodeError::NotRepresentable { index: i, frac: f.0 }),
        }
    }
    Ok(out)
}

/// [`decode_at`] without the output: the same verdict and the same (lowest)
/// failing index, in parallel and with no allocation.
pub fn decode_check(vals: &[B], f: Frac) -> Result<(), DecodeError> {
    use rayon::prelude::*;
    let p2 = crate::wide::pow2::<B>(f.0 as i32);
    match vals
        .par_iter()
        .enumerate()
        .with_min_len(1 << 14)
        .find_first(|(_, v)| crate::wide::decompose_exact_dyadic_at::<B>(**v, p2, MANTISSA_BITS).is_none())
    {
        Some((index, _)) => Err(DecodeError::NotRepresentable { index, frac: f.0 }),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Class-1 LEAF exponents (DYADIC_REWORK.md §2).
// ---------------------------------------------------------------------------

/// The public exponent of a QUANTIZED buffer, read straight off the format.
///
/// This is mechanism (1) of DYADIC_REWORK.md §2.1 and the one the rework prefers
/// everywhere it applies: `T::dyadic()` returns `(sign, m, k)` with the value
/// exactly `±m·2^k`, so the buffer's shared frac is `max_i (-k_i)_+`. Exact, O(n),
/// no field arithmetic, and — the point — **nothing is inferred from a field
/// element's magnitude**, so there is no alias to have.
///
/// Replaces the five hand-copied `fp8_finest_frac` / `bf16_finest_frac` /
/// `finest_frac` twins (`resident::attn::block`, `resident::model::faithful_inference`,
/// `resident::model::faithful`, `stark::attn::decode_ext`, `stark::attn::faithful_ext`,
/// `stark::mlp::faithful_ext`, `stark::forward`; plus `llama_mixed`, deleted
/// 2026-08-06) — kept
/// bit-compatible with them so a call site can be switched one at a time.
/// PARALLEL above [`crate::stark::requant_ext::PAR_MIN`] and bit-identical: the
/// reduction is a `max` over `u32` (associative and commutative) of a pure
/// per-element read of the format, so the answer cannot depend on the visiting
/// order. At real 1B dims the attention projections alone are ~10 M elements per
/// layer through here.
pub fn quantized_frac<T: Dyadic>(v: &[T]) -> Frac {
    use rayon::prelude::*;
    let ceil = frac_ceiling::<T>();
    let par_min = crate::stark::requant_ext::PAR_MIN;
    if v.len() < par_min {
        return Frac(scan_frac(v, ceil));
    }
    // LEVER B (`fp8-frac-the-next-lever-2026-09-23.md` §5.2). Scan a SERIAL
    // PREFIX first, because the reduction is a `max` bounded above by
    // [`frac_ceiling`]: the first element attaining the ceiling ends the scan.
    // Measured on the real 1B checkpoint: all 1280 attention weight tensors
    // reduce to `format_max::<Fp8>() = 9`, first attained at element 327 of
    // 131 072 on average (max 4636), so this returns before rayon is ever asked
    // for a worker. MEASURED at that width on 22 threads: 0.43-0.66 µs against
    // the old spelling's 134-190, i.e. **~270x LESS WALL**. The prefix is skipped
    // outright when no ceiling is proved, so a format with no early exit pays
    // nothing for one.
    let (head, tail) = v.split_at(if ceil.is_some() { par_min } else { 0 });
    let best = scan_frac(head, ceil);
    if Some(best) == ceil {
        return Frac(best);
    }
    // LEVER C (§5.2). A `max` over 384 KiB is DISPATCH-bound, not compute-bound:
    // `par_iter().map(one).max()` splits to a leaf smaller than its own join
    // overhead and reduces one `u32` at a time. `par_chunks` with a SERIAL inner
    // scan is **2.3-3.2x LESS wall** at 131 072 elements on the same 22-thread
    // pool — 132-157 µs down to 44-57 — on the COARSE population, where lever B
    // cannot fire so this is the only lever running
    // (`measure_quantized_frac_at_the_real_weight_width`, min-of-batches).
    //
    // **THE WIDTH IS MEASURED, NOT CHOSEN.** Sweeping the chunk at 131 072
    // elements on 22 threads — new µs/call on the COARSE population, the one
    // where the early exit cannot fire so only this lever shows:
    //
    //   2048 -> 67.3   4096 -> 71.3   8192 -> 79.2   16384 -> 113.6   32768 -> 107.7
    //
    // A flat optimum at 2048-8192 and a clear degradation above it, which is the
    // OPPOSITE of what the finding's pool-size table reads like: the win is the
    // chunked serial inner loop, NOT a smaller worker count. `PAR_MIN` sits in
    // the measured band and is already the constant this function keys on, so
    // the fix costs no second knob.
    Frac(best.max(tail.par_chunks(par_min).map(|c| scan_frac(c, ceil)).max().unwrap_or(0)))
}

/// An upper bound on [`quantized_frac`]'s per-element map over **every bit
/// pattern** of `T`, or `None` when no bound is proved. This is what licenses
/// the early exit, so a wrong answer here is a moved DECLARED EXPONENT.
///
/// # Why this is NOT [`format_max`]
///
/// Two reasons, either of which alone would be a silent wrong answer:
///
/// 1. `format_max` returns a permissive `Frac(0)` for formats it does not know
///    (`Fp32`, `Fp16`, `Fixed12`). As an early-exit bound that ends every scan
///    at element 0 with the answer `0`.
/// 2. It is the format's DECLARED grid floor, not a bound over bit patterns.
///    `Bf16::dyadic`'s subnormal arm is `k = -BIAS - 6 = -133`, far past the
///    declared 21; only `Bf16::quantize`'s flush-to-zero keeps such a pattern
///    out of a real buffer, and `quantized_frac` does not get to assume its
///    input came from `quantize`.
///
/// So the opt-in is per-format, and today it is FP8 alone — which is the format
/// all of `hst.fp8_frac` is in, and the reason that leaf went from 29.64 s to
/// 0.02 s on the box (`docs/findings/fp8-frac-the-next-lever-2026-09-23.md`
/// §9.8). FP8 is sound for every `u8` in
/// `exp`, not only the nominal `0..=15`: `Fp8::dyadic` yields `k = -BIAS - 2 =
/// -9` when `exp == 0` and `k = exp - BIAS - 3` otherwise, so `(-k)_+` is at
/// most 9 and falls monotonically once `exp >= 1`.
#[inline]
fn frac_ceiling<T: Dyadic>() -> Option<u32> {
    use std::any::TypeId;
    (TypeId::of::<T>() == TypeId::of::<crate::fp8::Fp8>()).then(|| format_max::<crate::fp8::Fp8>().0)
}

/// [`quantized_frac`]'s serial scan, stopping at the first BLOCK that attains
/// `ceil`.
///
/// The test is `== ceil`, not `>= ceil`: `ceil` is an upper bound, so equality
/// already proves the max is found, and an element that somehow exceeded the
/// bound keeps the scan running rather than truncating it at a wrong answer.
/// Fail-safe in the direction that matters.
///
/// # Why per BLOCK and not per element
///
/// The obvious spelling — `if f > best { best = f; if Some(best) == ceil { … } }`
/// on every element — is a MEASURED REGRESSION on the population where the exit
/// never fires: the data dependency through `best` stops LLVM vectorising what
/// `iter().map(one).max()` vectorises, and at a 2048-element activation width
/// that costs 1.85 -> 3.47 µs/call, i.e. **1.9x MORE wall**. The activation call
/// sites are 81 of the 161/177 calls per layer per forward, so shipping that
/// would have been a real regression hidden under a headline win.
///
/// Reducing a block branch-free and testing the ceiling once per block keeps
/// both: the vectorised inner loop, and an exit whose granularity (64 elements)
/// is far below the 327 the real checkpoint needs.
#[inline]
fn scan_frac<T: Dyadic>(v: &[T], ceil: Option<u32>) -> u32 {
    let one = |q: &T| -> u32 {
        let (_, m, k) = q.dyadic();
        if m != 0 && k < 0 { (-k) as u32 } else { 0 }
    };
    let Some(ceil) = ceil else {
        // No exit to hunt for, so do not pay a branch for one.
        return v.iter().map(one).max().unwrap_or(0);
    };
    let mut best = 0u32;
    for blk in v.chunks(EXIT_BLOCK) {
        best = best.max(blk.iter().map(one).max().unwrap_or(0));
        if best == ceil {
            return best;
        }
    }
    best
}

/// How often [`scan_frac`] tests the ceiling. See its doc for why this is not 1.
const EXIT_BLOCK: usize = 64;

/// The REALIZED exponent of a quantized buffer: the smallest frac at which every
/// value it actually holds is an exact dyadic.
///
/// # Why this is not [`quantized_frac`], and why both exist
///
/// `T::dyadic()` returns the format's own `(sign, m, k)` decomposition, and for a
/// floating alphabet that `m` is **not reduced**: `Fp8`'s `1.0` comes back as
/// `(false, 8, -3)`, so [`quantized_frac`] scores it 3. That is the right answer
/// to "what grid is this ALPHABET on" — the question a cast's target format asks,
/// where the frac has to cover every value the alphabet could have produced.
///
/// It is the wrong answer to "what frac is this BUFFER on". Reduce each mantissa
/// (`m·2^k = (m >> tz)·2^(k+tz)`, `m >> tz` odd) and the buffer's own shared frac
/// is `max_i (−(k_i + tz(m_i)))_+`, which is what a consumer that DECODES the
/// buffer — an RMSNorm reading `Σx²` at `2·in_frac + n_col`, say — must use. The
/// two differ by exactly the spare factors of two the data happens to carry: for
/// an all-even buffer the realized frac is one less, and it can be many less.
///
/// This is [`leaf_frac`] computed in the format domain instead of the field
/// domain: for a buffer of `T`s whose field images are class-1 leaves, both
/// return `max_i k_i` over the REDUCED decompositions. The `T` version needs no
/// field arithmetic, no `LEAF_FRAC_MAX` premise and no fallible path, so it is
/// the one to use wherever the values are still in the alphabet — notably on the
/// verify side, off a cast reveal's revealed targets. An all-zero buffer is
/// `Frac::ZERO`, matching both [`leaf_frac`] and [`quantized_frac`].
///
/// INVARIANT (tested): `realized_frac(v) <= quantized_frac(v)`. Both are a max
/// over elements, so equality holds iff some element ON THE FINEST GRID — one
/// attaining `quantized_frac`'s max — has an ODD format mantissa. An odd element
/// elsewhere does not close the gap.
pub fn realized_frac<T: Dyadic>(v: &[T]) -> Frac {
    Frac(
        v.iter()
            .map(|q| {
                let (_, m, k) = q.dyadic();
                if m == 0 {
                    return 0;
                }
                // Reduce to the odd mantissa: the value is unchanged, the
                // exponent rises by the mantissa's trailing zeros.
                let e = k + m.trailing_zeros() as i32;
                if e < 0 {
                    (-e) as u32
                } else {
                    0
                }
            })
            .max()
            .unwrap_or(0),
    )
}

/// Round a quantized buffer onto the `2^-f` grid, so that its
/// [`realized_frac`] is at most `f`.
///
/// # Why a buffer's frac is sometimes an INPUT and not only a measurement
///
/// Every other function here MEASURES an exponent. This one CHOOSES one, and it
/// exists because a consumer can carry a hard analytic ceiling on the frac it
/// will accept while the producer has no idea that ceiling exists. The concrete
/// case is RMSNorm: [`crate::stark::norm::RmsNormParams::max_in_frac`] is
/// `(62 − headroom − n_col)/2`, which at `d_model = 2048` is **19**, and real
/// Llama-3.2-1B's bf16 token embedding realizes **21** — so the site refuses the
/// checkpoint's own input, correctly, and the only honest lever is to state the
/// input on a coarser grid and prove THAT model.
///
/// It is a rounding, not a truncation and not a flush: an element already on the
/// grid is returned unchanged, and one below it is rounded to nearest (`m'·2^-f`
/// with `m' = round(m·2^(k+f))`), which for `f` at or above the buffer's own
/// realized frac is the identity on every element. Note that this moves the
/// REALIZED frac and not the [`quantized_frac`] one — the latter is a property of
/// the element's magnitude (its format exponent), and the only way to move that
/// is to flush small values away, which is a much larger change to the model for
/// the same budget.
///
/// The caller owns the decision that the perturbation is acceptable and should
/// say so at the call site; this function only makes it exact and one-line.
pub fn coarsen_to_frac<T: Dyadic>(v: &[T], f: Frac) -> Vec<T> {
    v.iter()
        .map(|&q| {
            let (sg, m, k) = q.dyadic();
            let drop = -(k + f.0 as i32);
            if m == 0 || drop <= 0 {
                return q;
            }
            let d = drop as u32;
            // Round to nearest on the 2^-f grid. `d >= 64` means every bit of the
            // mantissa is below the grid, so the element rounds to zero (or to one
            // ulp, if it is at least half of one).
            let m2 = if d >= 32 { 0u64 } else { ((m as u64) + (1u64 << (d - 1))) >> d };
            T::quantize_dyadic(sg, m2, -(f.0 as i32))
        })
        .collect()
}

/// The widest integer magnitude a buffer carries AT `frac`, in the INTEGER
/// domain (`DYADIC_REWORK.md` §2.4) — the input to [`operand_frac`].
///
/// Cap 64 is deliberately vacuous, exactly as in [`required_mantissa_bits`]:
/// this is a MEASUREMENT of the buffer the caller has already budget-checked,
/// not a check of its own.
pub fn max_magnitude_at(vals: &[B], frac: Frac) -> u64 {
    use rayon::prelude::*;
    let p2 = crate::wide::pow2::<B>(frac.0 as i32);
    // A max over `u64` is order-free, so the parallel reduction is exact.
    vals.par_chunks(1 << 14)
        .map(|c| {
            let mut m = 0u64;
            for &v in c {
                if let Some((_, mag)) = crate::wide::decompose_exact_dyadic_at::<B>(v, p2, 64) {
                    m = m.max(mag);
                }
            }
            m
        })
        .max()
        .unwrap_or(0)
}

/// **THE OPERAND-EDGE SCALE** (`CODESIGN_ARCHITECTURE.md` §2.2, "fp8 + per-block
/// scales"): the frac at which a buffer's quantized `T` TARGETS are stated, so
/// that the buffer's dynamic range is CENTERED on `T`'s grid instead of landing
/// wherever the dataflow's absolute exponent happens to put it.
///
/// # The defect this closes
///
/// A cast declares one frac and uses it for two different jobs: as the exponent
/// the WIDE field elements decode at, and as the exponent the TARGET alphabet is
/// quantized at. Tying them makes the quantization ABSOLUTE — the wide value's
/// real magnitude is rounded onto `T`'s fixed grid — which is right for a buffer
/// that already lives near `T`'s range and catastrophic for one that does not.
/// Measured at the operand edge on the real Llama-3.2-1B shape (2048/8192):
/// `h = silu ⊙ up` tops out at `2^1.7` against fp8's `2^8.9`, so **13.09 % of the
/// nonzero elements flushed to zero** and 0 % saturated — seven binades of the
/// format simply unused. Every other fp8 tensor in the tree carries a per-tensor
/// scale (`llama_loader::layer_scales`); this is the one that did not.
///
/// # The rule, and why it is verifier-recomputable
///
/// `max_mag` is the buffer's widest integer magnitude at its own frac
/// ([`max_magnitude_at`]), so its real top is `max_mag·2^-wide_frac`. The
/// returned `f_op` is the SMALLEST frac at which the same integers still fit
/// under `T`'s largest finite value:
///
/// ```text
///   f_op = min { f >= 0 : max_mag <= max_dyadic(T) · 2^f }
/// ```
///
/// i.e. the maximal scale-up that CANNOT saturate. The scale it implies is
/// `s = wide_frac − f_op` (signed: negative for a buffer whose top is already
/// over `T`'s max, which is the saturation case and the reason the rule is stated
/// as a bound rather than as "shift the top to the top binade").
///
/// Three properties the rest of the wiring depends on:
///
/// * **Deterministic.** One integer per element in, one integer out; no scan, no
///   float, no tolerance.
/// * **Verifier-recomputable by EQUALITY.** `max_mag` is the max over the cast
///   reveal's own magnitudes, which the verifier already reads
///   (`resident::model::sound::validate_exponents`' `mlp.h_op` row). So `f_op` is
///   not a prover parameter to be bounded — it is a value to be recomputed.
/// * **Saturation-free by construction.** `max_mag·2^-f_op <= max_dyadic(T)`, so
///   the `saturated` counter is a REGRESSION detector, not a tuning dial.
///
/// An all-zero buffer returns 0 (there is nothing to center).
pub fn operand_frac<T: Dyadic>(max_mag: u64) -> u32 {
    if max_mag == 0 {
        return 0;
    }
    let (sat_m, sat_k) = T::max_dyadic();
    // `sat_m·2^sat_k` as an exact u128. Every format in the tree has `sat_k >= 0`
    // (fp8 (15,5), bf16 (255,120), fp32 (…,104)); a hypothetical negative `sat_k`
    // would make the threshold a fraction, and rather than invent a rounding we
    // refuse to scale at all — a scale of zero is the pre-existing behaviour.
    if sat_k < 0 || sat_k > 96 {
        return 0;
    }
    let sat = (sat_m as u128) << sat_k;
    let m = max_mag as u128;
    // THE SHIFT LOOP, CLOSED. This used to be `while m > (sat << f) { f += 1 }`,
    // up to 55 trips (fp8 saturation `(15,5)`, `max_mag < 2^64`), and
    // `PCS_POSEIDON_SPIKE` §1.5 measured **8 388 656 calls per verify** at
    // L=16/seq 4096 — the largest witness-dependent loop in the verifier, and in
    // a circuit a leading-zero count rather than 55 iterations. It is one here
    // too: the answer is a difference of bit lengths, plus at most one correction.
    //
    // `f0 = bitlen(m) − bitlen(sat)` makes `sat << f0` share `m`'s binade, so the
    // two differ by less than a factor of two and one more shift always suffices.
    // No overflow: `m > sat` forces `bitlen(sat) < bitlen(m) <= 64`, so
    // `bitlen(sat) + f0 = bitlen(m) <= 64`.
    //
    // Held to the loop EXHAUSTIVELY over the interesting inputs by
    // `tests::operand_frac_is_the_shift_loop`.
    if m <= sat {
        return 0;
    }
    let f0 = m.ilog2() - sat.ilog2();
    if (sat << f0) >= m {
        f0
    } else {
        f0 + 1
    }
}

// ---------------------------------------------------------------------------
// WALL #6 — the PER-BLOCK operand scale.
// ---------------------------------------------------------------------------

/// **THE PER-BLOCK OPERAND SCALE** (`CODESIGN_ARCHITECTURE.md` §2.2, "fp8 +
/// per-block scales" for activations): one [`operand_frac`] per contiguous run of
/// `block` elements, computed from the widest INTEGER magnitude that run carries.
///
/// # Why per-block here, when per-block exponents were REJECTED elsewhere
///
/// Two different questions wear the same words, and conflating them is how this
/// repo would get it wrong twice:
///
/// * **The 62-bit MANTISSA budget** (`DYADIC_REWORK.md`). There the proposal was
///   to give a WIDE field buffer a per-block *exponent* so the shared-frac
///   representation could stop paying for its dynamic range. That was rejected
///   and stays rejected: a wide accumulator's magnitudes do not cluster by block,
///   so the blocks buy nothing and the machinery is pure cost.
/// * **The fp8 GRID** — this one. The question is not how many bits a shared frac
///   costs but WHERE, inside a 17-binade format, a group of values lands. Measured
///   on the real Llama-3.2-1B checkpoint at the `h` operand edge (L=16, seq 4,
///   d_ff 8192, layer 1): per-tensor flushes **28.41 %** of the nonzero SwiGLU
///   product to zero, per-row 13.30 %, per-512 0.93 %, **per-128 0.25 %**. The
///   outliers ARE localized here, in exactly the layout a contiguous block sees.
///
/// So: rejected for the mantissa budget, correct for outlier control on the fp8
/// grid. The distinction is the buffer's role — an accumulator versus an operand.
///
/// # Verifier-recomputable, per block, by EQUALITY
///
/// Each entry is [`operand_frac`] of ONE integer — the max magnitude of that
/// block — and those magnitudes are exactly what the operand-edge cast reveal
/// carries. So the block scales are not proof parameters to be bounded; the
/// verifier RECOMPUTES the whole vector (`cast::verify_chained_blocked_ext`) and
/// a prover cannot move one without moving the reveal it is derived from.
pub fn block_operand_fracs<T: Dyadic>(mags: &[u64], block: usize) -> Vec<u32> {
    assert!(block > 0, "block size must be positive");
    mags.chunks(block)
        .map(|c| operand_frac::<T>(c.iter().copied().max().unwrap_or(0)))
        .collect()
}

/// The block size the operand edge uses for a buffer of `n` elements: the
/// real-pipeline convention (128, DeepSeek-style) clamped so a tiny CPU-gate
/// tensor is one block and the per-tensor case is recovered exactly.
///
/// A PUBLIC function of the shape alone — prover and verifier compute it, nobody
/// declares it.
pub const OPERAND_BLOCK: usize = 128;

pub fn operand_block(n: usize) -> usize {
    if n == 0 {
        1
    } else {
        OPERAND_BLOCK.min(n)
    }
}

/// Refusal name of a wire-read operand block size the shape cannot give.
pub const H_OP_BLOCK_REFUSAL: &str = "mlp.h_op_block";

/// Refusal name of an exponent-ledger frac sum that leaves u32.
pub const NAME_FRAC_OVERFLOW: &str = "exponent frac sum above u32";

/// A power of two in `1..=OPERAND_BLOCK`, as every `operand_block(2^k)` is.
pub fn h_op_block_plausible(block: usize) -> bool {
    block != 0 && block <= OPERAND_BLOCK && block.is_power_of_two()
}

// ---------------------------------------------------------------------------
// WALL #5a — the PER-TENSOR fp8 WEIGHT SCALE.
// ---------------------------------------------------------------------------

/// **THE PER-TENSOR WEIGHT SCALE** — the exponent the exporter folded INTO an
/// fp8 weight tensor, and which the forward has to fold back out.
///
/// `mixed.rs::quantize_weight` stores `code = fp8(w_real · 2^s)` with
/// `s = floor(log2(RESCALE_TARGET / max|w|))`, because `w_real` itself does not
/// fit e4m3 (a 0.0001 weight is under the format's `2^-9` floor). `s` is public
/// per-tensor FORMAT METADATA — the same trust class as the tensor's grid frac
/// ([`quantized_frac`]) — and the mixed path pays it back at the projection's
/// unscale (`mixed.rs`'s `2^-(s_a+s_w)`).
///
/// # Measured on Llama-3.2-1B: `s ∈ [8,12]` per tensor, `s_unemb = 9`
///
/// The resident sound path used to embed the RAW CODES, so every projection ran
/// `2^8`–`2^12` too large and layer 0's attention output measured `rms 1.08e4`
/// against a layer input of `1.9e-2` — an amplification of `5.7e5` where a
/// faithful forward is `O(1)`. That is not a precision question: the softmax and
/// the SiLU are nonlinear, so a uniformly inflated pre-activation is a DIFFERENT
/// MODEL, proven correctly (STATUS.md Table 3, wall #5a).
///
/// # Where the scale is paid back — at the OPERAND, not at the product
///
/// The field embedding the forward multiplies and the prover commits is
/// `code · 2^-s = w_real`, an exact field dyadic with the SAME integer mantissas
/// and a frac that is exactly `s` finer ([`scaled_weight_frac`]). Equivalent
/// arithmetic to the mixed path's per-product unscale, and strictly less
/// machinery: a product's exponent is DERIVED (and verifier-recomputed by
/// equality) while an operand's is a public leaf, so paying at the operand
/// leaves every `validate_exponents` row structurally unchanged — only the leaf
/// it reads moves.
///
/// # It is MANTISSA-NEUTRAL up to the first cast
///
/// The GEMM's field elements shrink by `2^s` and its declared frac grows by `s`,
/// so the integer magnitude `value·2^frac` — the quantity the 62-bit budget is
/// spent on — is IDENTICAL. What changes is everything downstream of the first
/// nonlinearity or format cast, which is the point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightScales {
    pub wq: i32,
    pub wk: i32,
    pub wv: i32,
    pub wo: i32,
    pub gate: i32,
    pub up: i32,
    pub down: i32,
}

impl WeightScales {
    /// All-zero — the identity, i.e. "the codes ARE the weights". The synthetic
    /// fixtures quantize `w_real` directly (no export scale), so this is their
    /// honest reading, not a placeholder.
    pub const NONE: WeightScales = WeightScales { wq: 0, wk: 0, wv: 0, wo: 0, gate: 0, up: 0, down: 0 };
}

/// The effective frac of a per-tensor-scaled fp8 weight tensor: the tensor
/// denotes `code·2^-s`, so it is a dyadic exactly `s` fracs finer than its code
/// grid.
///
/// Total in both directions. `s < 0` (a tensor whose codes were scaled DOWN)
/// makes the values coarser, and a frac cannot go below 0 — but at 0 the values
/// are integers, which is the coarsest true reading there is, so the floor is
/// EXACT rather than a conservative over-declaration.
pub fn scaled_weight_frac(code_frac: Frac, s: i32) -> Frac {
    Frac((code_frac.get() as i64 + s as i64).max(0) as u32)
}

/// The field embedding of a per-tensor-scaled fp8 weight tensor: `code · 2^-s`,
/// the REAL weight. Exact — `2^-s` is a field element and the mantissas do not
/// move.
///
/// The ONE definition, so the tensor the forward multiplies and the tensor the
/// prover COMMITS cannot drift apart (`fix-one-grep-for-siblings`: a mismatch
/// here is a silent `VERIFIED=false`, not a panic).
///
/// PARALLEL above [`crate::stark::requant_ext::PAR_MIN`]. This is a per-element
/// map, not a reduction, so there is no associativity question at all: an
/// indexed `collect()` preserves index order and the output vector is
/// byte-identical. It matters twice per weight tensor at real 1B dims — once
/// building the committed tensor and once feeding [`leaf_frac`].
/// [`leaf_frac`] of [`scaled_weight_field`], **without building the vector in
/// between**.
///
/// The composition was a map immediately followed by a reduce, and the map's
/// output was a `Vec<B>` of one field element per weight — 134 MiB per MLP
/// tensor at real 1B dims, built three times per layer, scanned once and
/// dropped. That is not merely an allocation: measured on this laptop, glibc
/// mmaps a buffer that size and munmaps it on drop, so every LATER large
/// allocation re-faults its pages, and untouched memory-bound leaves elsewhere
/// in the prove phase came out **28–36% slower** (`res.restrict` 0.410 → 0.524 s,
/// `open.v` 0.229 → 0.312 s). Setting `MALLOC_MMAP_THRESHOLD_` recovers all of
/// it, which is the confirmation that the churn — not the arithmetic — was the
/// cost. The fix is to stop building the buffer, not to tune the allocator.
///
/// **Bit-identical to the composition, structurally**: the per-element value is
/// computed by the same expression, and the reduction is a `min` over `u32`,
/// which is associative, commutative and exact, so no reassociation question
/// arises whatever order rayon folds in. Gated by
/// `the_fused_leaf_frac_is_the_composition_it_replaces`, which runs the two
/// against each other.
pub fn scaled_weight_leaf_frac<T: Dyadic>(w: &[T], s: i32) -> Option<Frac> {
    use rayon::prelude::*;
    let inv = (s != 0).then(|| crate::wide::pow2::<B>(-s));
    let one = |q: &T| -> Option<u32> {
        let f = q.to_field::<B>();
        let v = match inv {
            Some(i) => f * i,
            None => f,
        };
        if v.is_zero() {
            return Some(LEAF_FRAC_MAX);
        }
        let (_, m) = crate::wide::decompose_exact_dyadic::<B>(v, LEAF_FRAC_MAX, LEAF_MAG_MAX)?;
        Some(if m != 0 { m.trailing_zeros() } else { LEAF_FRAC_MAX })
    };
    let drop = if w.len() >= crate::stark::requant_ext::PAR_MIN {
        w.par_iter().map(one).try_reduce(|| LEAF_FRAC_MAX, |a, b| Some(a.min(b)))?
    } else {
        w.iter().map(one).try_fold(LEAF_FRAC_MAX, |a, b| b.map(|b| a.min(b)))?
    };
    Some(Frac(LEAF_FRAC_MAX - drop.min(LEAF_FRAC_MAX)))
}

pub fn scaled_weight_field<T: Dyadic>(w: &[T], s: i32) -> Vec<B> {
    use rayon::prelude::*;
    // `None` keeps the `s == 0` fast path free of the multiply the original
    // avoided; the branch is loop-invariant and hoisted.
    let inv = (s != 0).then(|| crate::wide::pow2::<B>(-s));
    let one = |q: &T| -> B {
        let f = q.to_field::<B>();
        match inv {
            Some(i) => f * i,
            None => f,
        }
    };
    if w.len() >= crate::stark::requant_ext::PAR_MIN {
        w.par_iter().map(one).collect()
    } else {
        w.iter().map(one).collect()
    }
}

// ---------------------------------------------------------------------------
// WALL #4 — the RMSNorm row scale's PER-SITE public exponent.
// ---------------------------------------------------------------------------

/// How many significant bits a derived RMSNorm row scale must carry, at every
/// site, whatever that site's activation magnitude.
///
/// Six is the training path's long-standing `TARGET_SCALE_BITS`
/// (`resident::model::train_sound::rms_site`); the constant lives here so the
/// inference and training derivations cannot drift (`fix-one-grep-for-siblings`).
pub const ROW_SCALE_TARGET_BITS: u32 = 6;

/// **THE PER-SITE ROW-SCALE EXPONENT — the cure for wall #4.**
///
/// A row scale `r_i ≈ 1/rms_i` is carried as `rm_i·2^-k` with `rm_i` a POSITIVE
/// INTEGER, so `2^-k` is the smallest scale the encoding can express at all. Pin
/// `k` to one global constant and the normalizer **saturates** the moment a
/// site's `rms` passes `2^k`: `rm_i` clamps at 1, RMSNorm silently stops
/// normalizing, and the block output overshoots by `rms·2^-k`.
///
/// That is a *depth* bug, not a width bug, and it is the whole of wall #4. The
/// overshoot enters the residual, so the next layer's `rms` is larger, so its
/// own scale saturates harder — measured on the real Llama-3.2-1B checkpoint at
/// `k = 6`: `rms(xc) = 1.1e4` against a representable floor of `2^-6`, the MLP
/// output landing at `2^29.5` where the residual it is added to is `2^16.6`, and
/// the residual then growing `~2^10` per layer until `mlp h (silu⊙up)` needs 63
/// mantissa bits against 62 at **layer 2**. Full width proves fine at depth 1;
/// the narrowest width dies at depth 3. Depth was the only variable because the
/// saturation compounds only with depth.
///
/// The cure is the same public-exponent design the rest of the pipeline already
/// uses for every other buffer: `k` is a PER-SITE public exponent, chosen as the
/// smallest one that leaves every row `target_bits` significant bits:
///
/// ```text
///   k = min { k >= 0 : round(2^k / rms_i) >= 2^target_bits  for every row i }
/// ```
///
/// # Why this is value-preserving, and needs no new protocol
///
/// `r` is a PUBLIC protocol input on the inference path. Its exponent is already
/// read per site, from the values themselves, by both the forward
/// (`scale::leaf_frac(r)`) and the verifier
/// (`resident::model::sound::validate_exponents`, which recomputes
/// `n1 = rowscale(x_frac, leaf_frac(attn_r[l]))` for every layer `l`). So the
/// machinery for a per-site exponent was always there and always validated —
/// what was missing was that the DERIVATION pinned one `k` for every site. No
/// new equality row, no new absorb, no new rounding: the rsqrt was always
/// rounded, and this rounds it *more accurately*.
///
/// # It is bit-neutral at the sites it feeds
///
/// Raising `k` raises `n1_frac = x_frac + k` and `h`'s analytic frac by exactly
/// `k`, and shrinks `|n1|`, `|h|` by the same `2^k` — the mantissa WIDTH at those
/// sites is invariant (that invariance is why `stark::requant_ext`'s cap could not
/// be moved by a value-preserving cast either). What it buys is downstream: with
/// a normalizer that actually normalizes, the block output stops overshooting, so
/// the residual stops growing with depth and `x_frac`/`max|x|` stay bounded.
///
/// # Failure is loud
///
/// A site whose rows span more than `62 − target_bits` binades of `rms` cannot be
/// given one shared `k`; rather than silently truncate, this returns `None` and
/// the caller reports the numbers.
pub fn row_scale_frac(rms: &[f64], target_bits: u32) -> Option<Frac> {
    // Rows with a zero rms carry no information about `k` (their scale is the
    // fallback `r = 1`), so they must not veto one.
    let live: Vec<f64> = rms.iter().copied().filter(|r| *r > 0.0 && r.is_finite()).collect();
    if live.is_empty() {
        return Some(Frac::ZERO);
    }
    let floor = (1u64 << target_bits) as f64;
    (0..=MANTISSA_BITS)
        .find(|&k| live.iter().all(|&r| (2f64.powi(k as i32) / r).round() >= floor))
        .map(Frac)
}

/// The per-row RMS of a `rows × cols` activation, decoded at its own frac.
///
/// f64 is exact enough for a SCALE: the row scale is a rounded rsqrt whose
/// accuracy target is [`ROW_SCALE_TARGET_BITS`] bits, and f64 carries 53. The
/// values it reads are exact dyadics by construction, so nothing is being
/// estimated except the square root itself.
pub fn row_rms(x: &[B], frac: Frac, rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(x.len(), rows * cols, "row_rms: shape");
    let unit = 2f64.powi(-(frac.0 as i32));
    (0..rows)
        .map(|i| {
            let ms: f64 = x[i * cols..(i + 1) * cols]
                .iter()
                .map(|&v| {
                    // Cap 64 is a MEASUREMENT cap, as everywhere else in this file.
                    let m = crate::wide::decompose_exact_dyadic::<B>(v, frac.0, 64)
                        .map_or(0u64, |(_, m)| m);
                    let a = m as f64 * unit;
                    a * a
                })
                .sum::<f64>()
                / cols as f64;
            ms.sqrt()
        })
        .collect()
}

/// **THE ROW-SCALE DERIVATION** both the inference harness and the training
/// forward use: one PUBLIC per-site exponent ([`row_scale_frac`]) and one
/// rounded integer rsqrt magnitude per row.
///
/// Returns `(r, k)` with `r_i = rm_i·2^-k`. Every `rm_i` is forced ODD, so
/// `leaf_frac(r) == k` exactly — an even magnitude reduces, and the forward is
/// entitled to the reduced exponent (measured in the training seam gate).
///
/// `target_bits == 0` reproduces the historical fixture `r = 1` (RMSNorm as the
/// IDENTITY), which is what every pre-wall-#4 budget measurement was taken under
/// and which is retained only so those gates still mean what they meant.
pub fn rmsnorm_row_scales(
    x: &[B],
    frac: Frac,
    rows: usize,
    cols: usize,
    target_bits: u32,
) -> (Vec<B>, Frac) {
    if target_bits == 0 {
        return (vec![B::from(1u64); rows], Frac::ZERO);
    }
    let rms = row_rms(x, frac, rows, cols);
    let k = row_scale_frac(&rms, target_bits).unwrap_or_else(|| {
        let (lo, hi) = rms.iter().copied().filter(|r| *r > 0.0).fold(
            (f64::INFINITY, 0f64),
            |(lo, hi), r| (lo.min(r), hi.max(r)),
        );
        panic!(
            "no shared row-scale exponent k <= {MANTISSA_BITS} gives every row \
             {target_bits} significant bits of RMSNorm scale (row rms spans {lo:.3e} \
             .. {hi:.3e} over {rows} rows). The site's activation has run away; see \
             scale::row_scale_frac (wall #4)."
        )
    });
    let two_k = 2f64.powi(k.0 as i32);
    let r = rms
        .iter()
        .map(|&rms_i| {
            // A zero row would divide by zero; `r = 1` is what an un-normalized
            // row means anyway, and it cannot be the row that pinned `k`.
            let scale = if rms_i > 0.0 { two_k / rms_i } else { two_k };
            let rm = (scale.round().max(1.0) as u64) | 1;
            crate::wide::fixed_point_to_field::<B>(false, rm, k.0)
        })
        .collect();
    (r, k)
}

/// Tighten an ANALYTIC exponent bound to the buffer's true shared exponent —
/// mechanism (3) of DYADIC_REWORK.md §2.1.
///
/// `analytic` must be an upper bound produced by the combinators above, so every
/// element decodes exactly at it. Then `m_i = v_i·2^analytic` are integers and
/// the buffer's true shared frac is `analytic − min_i trailing_zeros(m_i)`:
/// dropping that many fracs divides every mantissa by a common power of two and
/// keeps them all integral.
///
/// **One decompose per element, no search, no scan.** The result is always
/// `≤ analytic`, so it can only ever *shrink* the mantissa the cast has to carry
/// — which is the whole reason to bother, since the analytic bound at the MLP
/// residual is 9 fracs looser than the truth (measured; DYADIC_REWORK.md §1).
///
/// `None` — fail-closed — when some element does NOT decode at `analytic`. That
/// means the analytic chain is wrong upstream, and inventing an exponent here
/// would hide exactly the bug this rework exists to surface.
///
/// # The decode pass is COMPLETE, and that is load-bearing (review R5/R6)
///
/// An earlier version short-circuited (`if drop == 0 { break }`) as soon as one
/// element pinned the answer. That is a valid optimisation for the *frac* and a
/// silent defeat of the *contract*: every element after the break was never
/// decoded, so a buffer containing undecodable elements returned
/// `Some(analytic)` and the caller went on to declare that frac at a cast. The
/// tell was order-dependence — `tighten([odd@10, 5·2^-11], 10)` answered
/// `Some(10)` while the SAME buffer reversed answered `None`. Observed
/// downstream as a run dying several frames later inside
/// `gpu_pipeline::cast_resident` with "declared frac F … N TOO COARSE", i.e.
/// blaming the exponent THREADING for what is a representation-budget failure.
/// The pass is now unconditional: one decompose per element, every element.
pub fn tighten(vals: &[B], analytic: Frac) -> Option<Frac> {
    let mut drop = analytic.0;
    for &v in vals {
        if v.is_zero() {
            continue;
        }
        // NOTE: no early exit. `drop` may already be 0, but every remaining
        // element still has to prove it decodes at `analytic` — that check IS
        // the fail-closed contract, not a by-product of computing the frac.
        let (_, m) = crate::wide::decompose_exact_dyadic::<B>(v, analytic.0, MANTISSA_BITS)?;
        if m != 0 {
            drop = drop.min(m.trailing_zeros());
        }
    }
    Some(Frac(analytic.0 - drop))
}

/// Width of the widest mantissa the buffer carries AT `frac` — the quantity the
/// 62-bit budget is about. `None` if some element does not decode there.
/// One decompose per element; no search.
pub fn mantissa_bits_at(vals: &[B], frac: Frac) -> Option<u32> {
    let mut w = 0u32;
    for &v in vals {
        let (_, m) = crate::wide::decompose_exact_dyadic::<B>(v, frac.0, MANTISSA_BITS)?;
        w = w.max(64 - m.max(1).leading_zeros());
    }
    Some(w)
}

/// How far a leaf scan looks. A class-1 leaf is a quantized tensor or a host
/// scalar table, never an accumulator, so its exponent is small; 40 is far above
/// bf16's grid floor (21) and still leaves 22 bits of mantissa before the budget.
pub const LEAF_FRAC_MAX: u32 = 40;

/// The magnitude cap a class-1 LEAF must respect **once lifted to
/// [`LEAF_FRAC_MAX`]** — i.e. the precondition [`leaf_frac`] discharges instead
/// of assuming.
///
/// # Why a cap at all, and why THIS one (review R2)
///
/// [`leaf_frac`] used to scan `0..=LEAF_FRAC_MAX` for the mantissa-minimising
/// frac and document itself as fail-closed above 40. It was not: for a leaf whose
/// true frac is 45, EVERY scanned `f` is an alias, ~half of them clear a 62-bit
/// cap, and the scan returned `Some(garbage)` — measured 200/200 by the review's
/// R2. The failure is structural: a cap of 62 sits within a factor of two of
/// `p/2 ≈ 2^62.99`, so it rejects an alias with probability ≈ 0.5 and a scan of
/// 41 fracs will essentially always find one that passes.
///
/// The fix is to stop scanning and to make the cap BITE. A leaf `±m·2^-k` with
/// `k ≤ 40` lifts to the integer `m·2^(40-k)` at frac 40, so `LEAF_MAG_MAX`
/// bounds `bits(m) + (40 − k)`. Real class-1 leaves are nowhere near it:
///
/// | leaf | frac `k` | `bits(m)` | `bits(m)+40−k` |
/// |---|---|---|---|
/// | fp8 (e4m3) weight slice | ≤ 9 | ≤ 4 | ≤ 44 |
/// | bf16 SiLU / RoPE table | ≤ 21 | ≤ 8 | ≤ 48 |
/// | rsqrt row scalar at `r_frac` | `r_frac` | ≈ `r_frac` | ≈ 40 |
///
/// so 52 leaves ~4 bits of headroom over the worst real leaf while rejecting an
/// alias with probability `1 − 2^(52−63) = 1 − 2^-11` **per element** (`2^-11n`
/// over an `n`-element buffer) instead of 0.5. That is not a proof — it is a
/// statistical net, like every magnitude cap over Goldilocks — but it is eleven
/// bits of one instead of one, and above the sound range it now says `None`.
pub const LEAF_MAG_MAX: u32 = 52;

/// The public exponent of a class-1 LEAF whose format is not in the type system
/// (an rsqrt scalar, a RoPE / SiLU table, a field-embedded weight slice).
///
/// # Why this is not the deleted first-hit search
///
/// The old scans (`finest_dyadic_frac`, `field_finest_frac`) return the FIRST
/// `f` at which `x·2^f` fits under a magnitude cap. Over Goldilocks a genuine
/// fraction `m·2^-k` with `k > 0` clears a 62-bit cap at `f = 0` with
/// probability ≈ 0.5 (the centred representative is essentially uniform in
/// `[0, p/2)` and `p/2 ≈ 2^62.99`), so "first hit" answers 0 for about half of
/// all real inputs — the alias. Those scans buy back uniqueness by splitting the
/// 62-bit budget (`MAG + MAX ≤ 62`, e.g. 32/30), which is exactly the split that
/// makes `frac + mantissa` hit 77 at real 1B dims.
///
/// This function instead takes the frac that MINIMISES the mantissa. For a true
/// dyadic `x = ±m·2^-k` (`m` odd, `k ≤ LEAF_FRAC_MAX`):
///
/// * at `f = k` the mantissa is `m`;
/// * at `f > k` it is `m·2^(f-k)` — strictly larger;
/// * at `f < k` the value `x·2^f` is `m·2^(f-k)` with a genuine inverse in it,
///   i.e. a full-width field element, so it either exceeds the 62-bit cap or has
///   ≥ 62 significant bits — never fewer than `m`'s.
///
/// so the minimiser IS `k`, with **no split budget**: the whole 62 bits are the
/// mantissa's. That is the representation change this module's rework is about.
///
/// # It does not SCAN either (review R2)
///
/// The argument above is correct *given* `k ≤ LEAF_FRAC_MAX`, and that premise
/// is exactly what a scan cannot check: above 40 every probed frac is an alias,
/// ~half clear a 62-bit cap, and the scan happily returns one. So this function
/// does the same thing [`tighten`] does, with `LEAF_FRAC_MAX` as the analytic
/// bound and [`LEAF_MAG_MAX`] as the cap that makes the bound falsifiable:
///
/// * decode EVERY element at frac `LEAF_FRAC_MAX` under `LEAF_MAG_MAX` bits —
///   `None` (fail-closed) the moment one refuses;
/// * the shared frac is `LEAF_FRAC_MAX − min_i trailing_zeros(m_i)`.
///
/// One decompose per element, no search, and for a genuine leaf `±m·2^-k`
/// (`m` odd, `k ≤ 40`) it returns exactly `max_i k_i` — the same answer the
/// mantissa-minimising scan gives, obtained without the premise it could not
/// check. An all-zero buffer is `Frac::ZERO`, not a refusal.
///
/// # PARALLEL, and bit-identical
///
/// This is O(#params) — three calls over `d_model × d_ff` = 16.7 M elements per
/// layer at real 1B dims — and it was a plain serial `for`. The reduction is a
/// `min` over `u32`, which is associative *and* commutative, so the answer does
/// not depend on the order the elements are visited; `decompose_exact_dyadic` is
/// a pure function of its element. The fail-closed `None` is preserved by
/// `try_reduce`, which short-circuits — and since there is exactly one `None`
/// value, "which element refused first" cannot be observed in the result.
pub fn leaf_frac(vals: &[B]) -> Option<Frac> {
    use rayon::prelude::*;
    // The cap is LEAF_MAG_MAX, not MANTISSA_BITS: at 62 it cannot fire (see
    // LEAF_MAG_MAX's doc — 2^62 is within a factor of two of p/2), and a cap
    // that cannot fire is the defect class this module exists to kill.
    //
    // `LEAF_FRAC_MAX` is the identity of the `min`, and it is exactly what the
    // serial loop's `continue` contributed for a zero element / a zero mantissa.
    let one = |v: &B| -> Option<u32> {
        if v.is_zero() {
            return Some(LEAF_FRAC_MAX);
        }
        let (_, m) = crate::wide::decompose_exact_dyadic::<B>(*v, LEAF_FRAC_MAX, LEAF_MAG_MAX)?;
        Some(if m != 0 { m.trailing_zeros() } else { LEAF_FRAC_MAX })
    };
    let drop = if vals.len() >= crate::stark::requant_ext::PAR_MIN {
        vals.par_iter().map(one).try_reduce(|| LEAF_FRAC_MAX, |a, b| Some(a.min(b)))?
    } else {
        vals.iter().map(one).try_fold(LEAF_FRAC_MAX, |a, b| b.map(|b| a.min(b)))?
    };
    Some(Frac(LEAF_FRAC_MAX - drop.min(LEAF_FRAC_MAX)))
}

/// Everything ONE pass over a class-1 leaf can tell you: its shared frac AND the
/// width of its widest integer mantissa at that frac.
///
/// See [`leaf_frac_and_mantissa_bits`] for why the second field rides along.
///
/// # The fields are PRIVATE, and that is a fail-closed requirement
///
/// `mantissa_bits` becomes the second factor of the wall-#7 bound via
/// [`crate::resident::mlp::sound::DownMantissaBits::from_leaf`], and that bound
/// weakens MONOTONICALLY as the factor shrinks. Public fields would make
/// `LeafReading { frac: _, mantissa_bits: 0 }` constructible anywhere in the
/// crate — which is a `from_raw` in everything but name, and turns the guard
/// into the formality the newtype exists to prevent. A red-team pass executed
/// exactly that: `from_leaf(LeafReading { frac: Frac(17), mantissa_bits: 0 })`
/// returned a bound of 51 where the honest scan panics. So the ONLY way to
/// obtain one is [`leaf_frac_and_mantissa_bits`], which reads the tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafReading {
    /// Exactly [`leaf_frac`]'s answer.
    frac: Frac,
    /// Exactly `required_mantissa_bits(vals, frac)` — see the equivalence gate
    /// `the_fused_leaf_reading_is_the_two_scans_it_replaces`.
    mantissa_bits: u32,
}

impl LeafReading {
    /// The shared dyadic frac — exactly [`leaf_frac`]'s answer.
    pub fn frac(self) -> Frac {
        self.frac
    }

    /// The widest integer mantissa at [`Self::frac`], in bits.
    pub fn mantissa_bits(self) -> u32 {
        self.mantissa_bits
    }
}

/// [`leaf_frac`] AND [`required_mantissa_bits`] at that frac, in **one** pass.
///
/// # Why this exists — the wall-#7 guard's second factor was a second full scan
///
/// `resident::mlp::sound::guard_operand_spread` bounds `mlp.out`'s mantissa by
/// `row_l1_bits(h_op) + max_mantissa_bits(Wdown)`. The second term is a scan of
/// the WHOLE down-projection weight matrix (`d_model × d_ff` = 16.7 M elements at
/// real 1B dims), and the forward was already scanning that identical tensor one
/// line earlier to get its leaf frac. Two passes over 16.7 M field elements per
/// layer per forward, doing the same `decompose_exact_dyadic` per element:
/// **MEASURED 0.47 s of a 3.82 s witness (12.3 %)** at `d_model 512 / d_ff 2048 /
/// L=2`, and it is the bucket the M0-v6 sheet attributes the fixture's
/// `witness 21.67 → 26.04 s (+20 %)` regression to.
///
/// So the bound's second factor now RIDES the leaf-frac pass instead of taking
/// one of its own. Nothing about the bound changes — this returns the same two
/// numbers, and the equivalence is a gate, not a comment.
///
/// # Why the two readings are the same number, exactly
///
/// [`leaf_frac`] decodes every element at `LEAF_FRAC_MAX` and answers
/// `f = LEAF_FRAC_MAX − drop` with `drop = min_i trailing_zeros(m_i)`. Because
/// `drop ≤ trailing_zeros(m_i)` for every `i`, each element's mantissa at `f` is
/// exactly `m_i >> drop` — an exact shift, no rounding. `>> drop` is monotone and
/// so is bit-length, so
///
/// ```text
///     max_i bits(m_i >> drop)  =  bits((max_i m_i) >> drop)
/// ```
///
/// and tracking `max_i m_i` alongside `drop` in the same loop suffices.
///
/// Two edge cases are matched deliberately rather than incidentally, because
/// [`required_mantissa_bits`] charges `m.max(1)`:
///
/// * a ZERO element (or a nonzero field element decoding to `m = 0`) counts as
///   **1** bit there, so any non-empty buffer floors at 1 here;
/// * an EMPTY buffer is **0** bits there, and 0 here.
///
/// # Fail-closed direction is unchanged
///
/// `None` for exactly the inputs [`leaf_frac`] refuses — an element that will not
/// decode at `LEAF_FRAC_MAX` under [`LEAF_MAG_MAX`]. Note that this is STRICTLY
/// stricter than `required_mantissa_bits`' own 64-bit fallback: whenever this
/// returns `Some`, every element decoded under 52 bits at frac 40 and therefore
/// under 64 bits at `f ≤ 40`, so that fallback branch is unreachable on the
/// inputs the two functions are compared on. A caller that panics on `None`
/// (every caller does) is exactly as fail-closed as before.
/// ONE element's contribution to [`leaf_frac_and_mantissa_bits`]' two-field fold:
/// `(drop, mantissa)`, where `drop` is the element's trailing-zero count at frac
/// [`LEAF_FRAC_MAX`], **clamped to `LEAF_FRAC_MAX`**.
///
/// # Why this is a named function and not the closure it used to be
///
/// The clamp is the one line in that fold whose correctness does not follow from
/// associativity, and it is UNOBSERVABLE through the public function on today's
/// rayon — see [`leaf_frac_and_mantissa_bits`]' fold comment. A named function is
/// what lets `the_per_element_leaf_reading_is_clamped` assert the invariant
/// directly instead of hoping a schedule reveals it.
///
/// # Why the clamp lives HERE and not after the fold
///
/// [`leaf_frac`] and [`scaled_weight_leaf_frac`] end in `drop.min(LEAF_FRAC_MAX)`,
/// so their per-element reading may overshoot harmlessly. This one does NOT: its
/// caller computes both `max_m >> drop` and `Frac(LEAF_FRAC_MAX - drop)` from the
/// folded `drop` with no second clamp, so an overshoot is a wrong shift AND a
/// subtraction underflow. Per-element is therefore the only place the cap can sit.
///
/// `None` on exactly the inputs [`leaf_frac`] refuses.
fn leaf_drop_and_mantissa(v: B) -> Option<(u32, u64)> {
    if v.is_zero() {
        return Some((LEAF_FRAC_MAX, 0));
    }
    let (_, m) = crate::wide::decompose_exact_dyadic::<B>(v, LEAF_FRAC_MAX, LEAF_MAG_MAX)?;
    // A zero mantissa left `drop` alone in the serial loop; the identity element
    // does the same here. `max_m.max(0)` is likewise a no-op.
    //
    // **THE `.min(LEAF_FRAC_MAX)` IS LOAD-BEARING AND IS NOT THE IDENTITY.** The
    // serial loop seeded `drop = LEAF_FRAC_MAX` and only ever took a `min`, so it
    // CLAMPED. `m` may carry up to `bits(LEAF_MAG_MAX)` trailing zeros — an
    // integer-valued weight such as `m = 2^51`, i.e. the value `2^11` — so an
    // uncapped `51` would answer a NEGATIVE frac where the serial loop answered 0.
    Some((if m != 0 { m.trailing_zeros().min(LEAF_FRAC_MAX) } else { LEAF_FRAC_MAX }, m))
}

pub fn leaf_frac_and_mantissa_bits(vals: &[B]) -> Option<LeafReading> {
    use rayon::prelude::*;
    // **PARALLEL ABOVE `PAR_MIN`, AND BIT-IDENTICAL** — same policy, same
    // threshold and same justification as [`quantized_frac`] a few hundred lines
    // up. The whole pass is a two-field reduction, `min` over `drop` and `max`
    // over `max_m`: both associative AND commutative over a pure per-element read
    // of the format, so neither the visiting order nor the split can reach the
    // answer. `?` becomes a `None` that propagates through the combiner, which
    // refuses on EXACTLY the inputs the serial `?` refused on.
    //
    // Why it matters here and not only at the reference shape: this is the
    // forward's per-layer scan of the gate, up and down weights —
    // `3 · d_model · d_ff` = **50.3 M elements per layer, 805 M per forward** at
    // real Llama-3.2-1B widths, INDEPENDENT of the sequence length. At the demo's
    // short window (s = 64) it is ~100× every activation-side scan in the MLP
    // half put together, and it was running on one core of 22. The call site
    // (`resident::model::faithful_inference`, region `fwd.mlp.wleaf`) already
    // says in a comment that these are "two SERIAL scans … re-run on EVERY
    // forward pass over weights that never change".
    //
    // NOT the whole fix: the work is also LOOP-INVARIANT, and a reading memoised
    // per resident weight (the `GpuPipeline::b_small_ints` pattern) would delete
    // it rather than spread it. That buys nothing for a ONE-forward process — the
    // speculative acceptor is exactly that — so this is the half that helps the
    // measured case, and the memo is named as the follow-up rather than built.
    let one = |v: &B| leaf_drop_and_mantissa(*v);
    let ident = || Some((LEAF_FRAC_MAX, 0u64));
    let comb = |a: Option<(u32, u64)>, b: Option<(u32, u64)>| match (a, b) {
        (Some((d0, m0)), Some((d1, m1))) => Some((d0.min(d1), m0.max(m1))),
        _ => None,
    };
    // ONE spelling for both schedules. The serial arm `fold`s rather than
    // short-circuiting, so a refused buffer still reads to the end — a cost
    // difference on a path every caller panics on, never a value difference.
    //
    // **THE CLAMP IN `one` IS DEFENCE, NOT A LIVE FIX — SAY SO IN BOTH
    // DIRECTIONS.** `reduce(identity, op)` as rayon implements it today seeds
    // EVERY chunk's fold from `identity`, so `LEAF_FRAC_MAX` is always in the
    // combine and a `one` with no clamp would answer correctly anyway. EXECUTED
    // 2026-09-23: delete the `.min(LEAF_FRAC_MAX)` and the whole battery still
    // passes, including its purpose-built "integers only, past PAR_MIN" case and
    // a sweep of even-integer buffers at 4096…16385. The mutant SURVIVES the
    // public function, and a comment that claimed otherwise stood here for a day.
    //
    // What the clamp defends is the CONTRACT: `reduce`'s identity is documented
    // as an identity, not as a guaranteed fold seed, and the sibling `reduce_with`
    // has no identity at all — one edit to either side and the hazard is live, in
    // a function whose `Frac(LEAF_FRAC_MAX - drop)` would then underflow. Keep it.
    // It is gated where it IS observable, on `leaf_drop_and_mantissa` directly
    // (`the_per_element_leaf_reading_is_clamped`), which is why that closure is a
    // named function.
    let folded = if vals.len() >= crate::stark::requant_ext::PAR_MIN {
        vals.par_iter().map(one).reduce(ident, comb)
    } else {
        vals.iter().map(one).fold(ident(), comb)
    };
    let (drop, max_m) = folded?;
    // `>> drop` is exact for every element by the definition of `drop`.
    let widest = max_m >> drop;
    let mantissa_bits = if vals.is_empty() {
        0
    } else {
        // `widest.max(1)` mirrors `required_mantissa_bits`' `m.max(1)`, which
        // charges a zero element one bit. It is the ONLY floor here: any nonzero
        // `widest` already yields >= 1, so a second outer `.max(1)` would be a
        // guard that cannot fire.
        64 - widest.max(1).leading_zeros()
    };
    Some(LeafReading { frac: Frac(LEAF_FRAC_MAX - drop), mantissa_bits })
}

/// **DIAGNOSTIC / REFERENCE ONLY — this one really is a scan, and a scan aliases.**
///
/// The buffer's shared dyadic frac as the max over elements of each element's
/// mantissa-minimising frac ([`min_mantissa_frac`]). Correct whenever every
/// element's true frac is `≤ max_scan` AND its mantissa is narrow; **wrong, with
/// no signal, otherwise** — see [`min_mantissa_frac`]'s "when it aliases".
/// [`leaf_frac`] is the fail-closed replacement and is what the dataflow calls;
/// this stays for the independent reference and the `ZKML_FRAC_TRACE` reports,
/// where a heuristic reading is the point.
pub fn observed_frac(vals: &[B], max_scan: u32) -> Option<Frac> {
    let mut f = 0u32;
    for &v in vals {
        if v.is_zero() {
            continue;
        }
        let (k, _) = min_mantissa_frac(v, max_scan)?;
        f = f.max(k);
    }
    Some(Frac(f))
}

/// What a buffer actually costs at ONE shared scale — the number the rework has
/// to keep under [`MANTISSA_BITS`].
///
/// Returns `(shared_frac, shared_mantissa_bits, offgrid)`. `shared_frac` is the
/// max over elements of each element's mantissa-minimising frac; **`shared_mag`
/// is then the width of the widest mantissa AT THAT SHARED FRAC**, not the max of
/// the per-element minima. The distinction is the whole measurement: a buffer of
/// a coarse-but-large residual plus a fine-but-small MLP output has small numbers
/// in both columns of the naive report and still overflows, because the coarse
/// elements have to be lifted `shared_frac − own_frac` bits to be added.
///
/// The reporting primitive behind DYADIC_REWORK.md §1's budget table.
///
/// **HEURISTIC, and REPORTING-ONLY.** `shared_frac` comes from
/// [`min_mantissa_frac`], which aliases on wide mantissas and is blind to an
/// over-budget true frac (see its doc, and review R1/R1b/R8). The `mag` column is
/// then exact *given* that frac. Nothing on the proving or verifying path calls
/// this; the numbers it produces are for reading, and every table derived from it
/// in DYADIC_REWORK.md should be read as "±a few bits, single-element readings
/// unreliable".
pub fn buffer_budget(vals: &[B], max_scan: u32) -> (u32, u32, usize) {
    let (mut shared, mut off) = (0u32, 0usize);
    for &v in vals {
        match min_mantissa_frac(v, max_scan) {
            Some((f, _)) => shared = shared.max(f),
            None => off += 1,
        }
    }
    let mut mag = 0u32;
    for &v in vals {
        if let Some((_, m)) = crate::wide::decompose_exact_dyadic::<B>(v, shared, MANTISSA_BITS) {
            mag = mag.max(64 - m.max(1).leading_zeros());
        } else if !v.is_zero() {
            // Cannot even be represented at the shared frac under the budget —
            // report the ceiling so the caller sees the overflow rather than a
            // silently small number.
            mag = mag.max(MANTISSA_BITS + 1);
        }
    }
    (shared, mag, off)
}

// ---------------------------------------------------------------------------
// The exponent ledger (DYADIC_REWORK.md §2.3) — where the PUBLIC exponent lives
// in the proof.
// ---------------------------------------------------------------------------

/// The Fiat–Shamir domain tag for the exponent ledger, in the repo's
/// `zkml/<name>/vN` convention (matching `zkml_proto::cast::CAST_FRAC_TAG`). A
/// distinct tag matters: the fracs are `u32`s, and absorbing bare `u32`s into a
/// transcript that also absorbs indices and lengths is how a collision between
/// "this is an exponent" and "this is a row count" gets built.
pub const EXP_LEDGER_TAG: &[u8] = b"zkml/dyadic-exp-ledger/v1";

/// Every public exponent a proof depends on, in a fixed canonical order, with a
/// stable site tag.
///
/// # Why this exists
///
/// Before the rework the fracs (`cap.x_frac`, `cap.x3_frac`, `cap.mlp.xc_frac`,
/// `rope_out_frac`, the per-head `num_frac`) reached the verifier **inside the
/// prover's capture struct, out of band, and were never absorbed**. That is an
/// unbound public parameter — the same defect class as the unbound Ligero
/// opening in `fs-ordering-defect-class`. Absorbing the ledger under
/// [`EXP_LEDGER_TAG`] **before the first challenge is squeezed** makes every
/// downstream challenge depend on every exponent, so a prover and a verifier who
/// disagree about any exponent are running two different protocols and the
/// sum-checks do not close.
///
/// This is net (1) of the three in `DYADIC_REWORK.md` §2.3. It is the strong
/// one; the 62-bit mantissa cap is a statistical backstop worth one bit per
/// element and must not be relied on.
///
/// # Division of labour with `zkml_proto::cast::absorb_cast_frac`
///
/// They are complementary, not redundant, and the split is MEASURED. Each cast
/// argument absorbs its own `frac_bits` under `CAST_FRAC_TAG`, which covers every
/// exponent a cast consumes. **Three of this model's nine exponent sites are not
/// consumed by any cast** — `x0`, `layer.x`, and the per-head softmax numerator
/// `attn.head.num` (whose `pubp.num_fracs[h]` is read only by the prover; the
/// verifier checks its length and nothing else). With the ledger removed from
/// both sides, those three ACCEPT arbitrary values while the other six are caught
/// arithmetically — re-verified after the `CAST_FRAC_TAG` work landed, with the
/// same result. The ledger is what closes them, and it does so *before the first
/// challenge*, whereas a per-argument absorb necessarily happens mid-chain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExponentLedger {
    entries: Vec<(&'static str, u32)>,
}

impl ExponentLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one public exponent. `site` is a stable tag, not free text: it is
    /// absorbed, so renaming a site changes the transcript.
    pub fn push(&mut self, site: &'static str, frac: u32) -> &mut Self {
        self.entries.push((site, frac));
        self
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[(&'static str, u32)] {
        &self.entries
    }

    /// Absorb the whole ledger under [`EXP_LEDGER_TAG`]. Length-prefixed and
    /// site-tagged so that two different ledgers cannot serialise the same way
    /// by splitting differently.
    pub fn absorb(&self, t: &mut crate::transcript::Transcript) {
        self.absorb_tagged(EXP_LEDGER_TAG, t);
    }

    /// [`Self::absorb`] under another domain tag, with the same framing.
    pub fn absorb_tagged(&self, tag: &[u8], t: &mut crate::transcript::Transcript) {
        t.absorb_bytes(tag);
        t.absorb_u64s(&[self.entries.len() as u64]);
        for (site, frac) in &self.entries {
            t.absorb_bytes(site.as_bytes());
            t.absorb_u64s(&[site.len() as u64, *frac as u64]);
        }
    }
}

// ---------------------------------------------------------------------------
// Measurement instrumentation for the dyadic rework (DYADIC_REWORK.md).
//
// The wall this rework exists to remove is a BUDGET question — "how many bits
// does frac + mantissa need at each cast site, at real dims" — and every
// previous attempt to answer it read an ALIASED frac (the first `f` at which a
// value happens to fit under 62 bits, which for a genuine fraction is `f = 0`
// about half the time). These two helpers answer it honestly: they scan for the
// frac that MINIMISES the mantissa, which for an exact dyadic is its true frac.
// Off unless `ZKML_FRAC_TRACE` is set; zero cost otherwise.
// ---------------------------------------------------------------------------

/// The (frac, mantissa-bits) pair that minimises the mantissa — i.e. the value's
/// true dyadic frac when it has one under `max_scan`. `None` when the value is
/// not an exact dyadic of bounded magnitude at any scanned frac.
///
/// # HEURISTIC. When it aliases (review R1), and why that is tolerable HERE
///
/// This is strictly better than the first-hit scan it replaced — that one
/// answered `f = 0` for ~half of all genuine fractions
/// (`min_mantissa_scan_is_not_the_first_hit_scan` pins the rate) — but it is not
/// exact. At any `f < k` the value is a pseudo-random field element, so the
/// chance that one of the `k` aliases happens to have a NARROWER mantissa than
/// the true `m` is about `k · 2^(mb − 64)`: negligible for a leaf (`mb ≈ 8`,
/// `k ≤ 21`), NOT negligible for an accumulator once `mb` reaches the mid-50s and
/// `k` the low 50s — which is precisely the MLP-residual shape this module
/// measures. The review's R1 measured it directly at `(mb, k) = (56, 54)`.
///
/// It is also blind in the other direction: a buffer that is over the 62-bit
/// budget at its TRUE frac cannot be seen by any 62-bit-capped scan, so an
/// over-budget reading is an alias too (review R8 — that is where the retracted
/// "77 bits" came from).
///
/// So: **reporting and diagnosis only.** Nothing on the proving or verifying path
/// may call this, or [`observed_frac`] / [`buffer_budget`] which are built on it.
/// The dataflow's exponents come from [`quantized_frac`] (exact, from the
/// format), the analytic combinators, [`tighten`] (exact, from an analytic
/// bound), or [`leaf_frac`] (exact, fail-closed) — none of which scan.
pub fn min_mantissa_frac(v: B, max_scan: u32) -> Option<(u32, u32)> {
    let mut best: Option<(u32, u32)> = None;
    for f in 0..=max_scan {
        if let Some((_, m)) = crate::wide::decompose_exact_dyadic::<B>(v, f, MANTISSA_BITS) {
            let mb = 64 - m.max(1).leading_zeros();
            if best.is_none_or(|(_, b)| mb < b) {
                best = Some((f, mb));
            }
        }
    }
    best
}

/// Per-cast-site budget report under `ZKML_FRAC_TRACE`: the DECLARED frac, the
/// worst mantissa the declaration actually produces, and the worst true frac in
/// the buffer. `declared_mag` is the number this rework has to keep under 62;
/// `true_frac` is what the deleted search would have returned.
///
/// Buffer-wide (it always was), but the `true_frac*` columns are HEURISTIC —
/// they come from [`min_mantissa_frac`]. `declared_mag_bits` is exact.
pub fn trace_cast_site(vals: &[B], declared: u32) {
    if !crate::runtime::flag("ZKML_FRAC_TRACE") {
        return;
    }
    let (mut worst_declared, mut worst_true, mut worst_sum, mut offgrid) = (0u32, 0u32, 0u32, 0usize);
    for &v in vals {
        if let Some((_, m)) = crate::wide::decompose_exact_dyadic::<B>(v, declared, MANTISSA_BITS) {
            worst_declared = worst_declared.max(64 - m.max(1).leading_zeros());
        }
        match min_mantissa_frac(v, 62) {
            Some((f, mb)) => {
                worst_true = worst_true.max(f);
                worst_sum = worst_sum.max(f + mb);
            }
            None => offgrid += 1,
        }
    }
    eprintln!(
        "[FRACSITE] n={} declared={declared} declared_mag_bits={worst_declared} \
         true_frac_max={worst_true} true_frac+mag_max={worst_sum} offgrid={offgrid} \
         budget={MANTISSA_BITS}",
        vals.len()
    );
}

/// How close to [`MANTISSA_BITS`] the measured worst buffer sits before
/// [`check_headroom`] starts complaining. The MLP residual measures 56 bits at
/// real 1B width (`DYADIC_REWORK.md` §1), so 4 bits of slack is the difference
/// between "tight, as designed" and "the margin is gone".
pub const HEADROOM_WARN_BITS: u32 = 4;
/// Which `tag`s [`check_headroom`] has already warned about, so a 16-layer run
/// reports each SITE once instead of once per buffer per layer.
///
/// **Was a single process-global `AtomicBool`** (red-team sweep, 2026-08-03,
/// F10). One latch for the whole process meant the FIRST site to come within
/// [`HEADROOM_WARN_BITS`] of the budget printed, and every later site —
/// including one with a strictly TIGHTER margin — was silenced for the run's
/// lifetime. That matters because `scripts/real_checkpoint_preflight.sh:85-86`
/// and `scripts/box_session_v2.sh:262-264` both read the presence/absence of a
/// `[DYADIC]` line as *the* budget signal ("a `[DYADIC]` line means
/// `scale::check_headroom` thinks the margin is nearly gone and names the next
/// lever") — and absence of a SECOND line meant nothing at all.
///
/// Now keyed on `tag`: per-site de-duplication is preserved (the point of the
/// latch) while a second, tighter site is no longer swallowed. The panic path
/// (`panic_over_budget`) was never affected and remains fail-closed; this was a
/// diagnostic under-report, not a soundness hole.
static HEADROOM_WARNED: std::sync::Mutex<Option<std::collections::HashSet<String>>> =
    std::sync::Mutex::new(None);

/// `true` the first time this `tag` is seen. Off the hot path: only reached
/// once a site is already within [`HEADROOM_WARN_BITS`] of the budget.
fn headroom_warn_is_new(tag: &str) -> bool {
    let mut g = match HEADROOM_WARNED.lock() {
        Ok(g) => g,
        // A diagnostic latch must never cascade someone else's panic.
        Err(poisoned) => poisoned.into_inner(),
    };
    g.get_or_insert_with(std::collections::HashSet::new).insert(tag.to_string())
}

/// Guard the mantissa margin at a renormalisation-free residual.
///
/// The rework removed the 32/30 split, so the whole 62 bits are the mantissa's
/// and the measured worst case (the MLP residual `x3 = x2 + out`) plateaus at
/// **56 bits across layers** — it does NOT compound, because the bf16 cast at
/// every layer boundary resets the exponent to the format grid. That leaves
/// 6 bits. This function makes the remaining margin *legible* rather than
/// something a future run discovers as an opaque panic:
///
/// * under 4 bits of slack → one `eprintln!` naming the escape hatch;
/// * over budget → a panic that says which escape hatch to take.
///
/// The escape hatch is `DYADIC_REWORK.md` §2.2, specified and NOT built: cast the
/// MLP output to bf16 before the residual add (one extra
/// `reduce::cast_reduce::<Bf16>` in `resident::layer_sound`), which drops the
/// residual's exponent from ~54 to ≤21. It is unbuilt because the measurement
/// says it is not needed at the widths tested, and shipping an unnecessary
/// protocol argument ahead of a box session is the more expensive mistake.
pub fn check_headroom(tag: &str, mantissa_bits: u32) {
    if mantissa_bits > MANTISSA_BITS {
        panic_over_budget(tag, mantissa_bits, "");
    }
    if MANTISSA_BITS - mantissa_bits < HEADROOM_WARN_BITS && headroom_warn_is_new(tag) {
        eprintln!(
            "[DYADIC] {tag}: mantissa {mantissa_bits}/{MANTISSA_BITS} bits — only {} bits of \
             margin left (measured plateau at real 1B width is 56). If a wider model or a \
             different weight distribution consumes the rest, the fix is DYADIC_REWORK.md §2.2 \
             (renormalise the MLP output before the residual), not a constant.",
            MANTISSA_BITS - mantissa_bits
        );
    }
}

/// The single source of the over-budget panic text, so [`check_headroom`] and
/// [`guard_budget`] cannot drift apart on which escape hatch they name.
fn panic_over_budget(tag: &str, mantissa_bits: u32, detail: &str) -> ! {
    panic!(
        "{tag}: mantissa needs {mantissa_bits} bits against a {MANTISSA_BITS}-bit budget.{detail} \
         Do NOT raise MANTISSA_BITS: 63 and 64 are vacuous over Goldilocks."
    )
}

/// The integer-domain reading of a buffer AT a frac: `(widest mantissa, common
/// trailing zeros over the nonzero mantissas)`, or `None` for an all-zero buffer.
///
/// The cap is 64 — deliberately vacuous — because this is a MEASUREMENT, not a
/// check. Over Goldilocks `decompose_exact_dyadic` is total at 64, and the
/// centred representative IS the true integer whenever `|m| < p/2 ≈ 2^62.99`, so
/// the reading is exact for anything that could legally be declared here. The
/// check is the caller's, on the numbers this returns.
fn integer_reading(vals: &[B], frac: Frac) -> Option<(u32, u32)> {
    use rayon::prelude::*;
    let p2 = crate::wide::pow2::<B>(frac.0 as i32);
    // (need, drop, any, multi-limb): max, min, or, or; order-free.
    let scan = |c: &[B]| {
        let (mut need, mut drop, mut any, mut bad) = (0u32, u32::MAX, false, false);
        for &v in c {
            match crate::wide::decompose_exact_dyadic_at::<B>(v, p2, 64) {
                Some((_, m)) if m != 0 => {
                    any = true;
                    need = need.max(64 - m.leading_zeros());
                    drop = drop.min(m.trailing_zeros());
                }
                Some(_) => {}
                None => bad = true, // multi-limb: impossible over Goldilocks
            }
        }
        (need, drop, any, bad)
    };
    let (need, drop, any, bad) = vals.par_chunks(1 << 14).map(scan).reduce(
        || (0u32, u32::MAX, false, false),
        |a, b| (a.0.max(b.0), a.1.min(b.1), a.2 | b.2, a.3 | b.3),
    );
    if bad {
        return Some((64, 0));
    }
    any.then(|| (need, drop.min(frac.0)))
}

/// The evidence an over-budget buffer offers, and BOTH levers it could need.
///
/// # Why this reports instead of classifying
///
/// A buffer over the budget is either (A) a genuine dyadic that is simply too
/// wide, which only a ROUNDING removes, or (B) not a dyadic at this declaration
/// at all, which no rounding touches. Two discriminators were tried and both were
/// wrong, in instructive ways:
///
/// * "are the elements placeable by [`min_mantissa_frac`]?" — that scan caps at
///   [`MANTISSA_BITS`] and therefore **cannot see an over-budget true frac at
///   all** (review R8; the retracted "77 bits" was this blindness). It called a
///   genuine 63-bit dyadic a loose bound.
/// * the same scan at cap 64, where an over-budget dyadic IS visible — but a WIDE
///   mantissa has narrower ALIASES (review R1), so a genuine 63-bit dyadic at
///   frac 54 reports a best reading of 57 and gets called an alias anyway. At
///   real-dims widths (45-63 bits) roughly a quarter of a genuine buffer's
///   elements have a narrower alias, so no threshold separates the cases.
///
/// The two are not reliably distinguishable from the field values, and asserting
/// a verdict that is wrong a quarter of the time is worse than handing over the
/// numbers. So: report the readings, name both levers with the tell for each, and
/// let the reader look at the dataflow — which is the only place the answer
/// actually lives. HEURISTIC, and only a panic message.
///
/// Sampled at 256 elements; this runs 63 decomposes each and the caller is on its
/// way to aborting.
fn over_budget_diagnosis(vals: &[B], analytic: Frac, declared: Frac, drop: u32) -> String {
    const SAMPLE: usize = 256;
    let (mut narrowest, mut widest_best, mut n) = (64u32, 0u32, 0usize);
    for &v in vals.iter().take(SAMPLE) {
        if v.is_zero() {
            continue;
        }
        n += 1;
        let mut best = 64u32;
        for k in 0..=62u32 {
            if let Some((_, m)) = crate::wide::decompose_exact_dyadic::<B>(v, k, 64) {
                best = best.min(64 - m.max(1).leading_zeros());
            }
        }
        narrowest = narrowest.min(best);
        widest_best = widest_best.max(best);
    }
    format!(
        " The declaration this site would make is frac {} ({drop} fracs tightened off the \
         analytic {}). Over {n} sampled elements the narrowest reading at ANY frac runs \
         {narrowest}..{widest_best} bits. TWO different faults produce this, they are not \
         reliably distinguishable from the values, and they need OPPOSITE fixes: \
         (A) the REPRESENTATION WALL (DYADIC_REWORK.md §1(b)) — the values are real and simply \
         too wide, cured only by a ROUNDING: take the §2.2 escape hatch, a proven bf16 cast \
         before this buffer is consumed (the `cast_reduce::<Bf16>` on `out` in \
         resident::layer_sound / `out_c` in resident::model::faithful_inference), or if that is already \
         on here, quantize the SiLU table to fp8 (~12 bits). The tell is that the buffer's \
         magnitudes are CLUSTERED and the widest-best reading is near {}. \
         (B) a WRONG UPSTREAM EXPONENT — the buffer is not a dyadic at this declaration, so no \
         renormalisation helps and the widths above are meaningless. The tell is that the \
         readings are spread up against 63-64, because an aliased element is uniform in the \
         centred range. Check the analytic chain that produced frac {} before reaching for a \
         rounding.",
        declared.0,
        analytic.0,
        required_mantissa_bits(vals, declared),
        analytic.0,
    )
}

/// The mantissa width the buffer ACTUALLY needs at `frac`, with no cap — the
/// honest reading of "how far over budget are we", which [`mantissa_bits_at`]
/// cannot give because it returns `None` the moment an element passes 62 bits.
///
/// Discharged in the INTEGER domain (§2.4): `decompose_exact_dyadic` with a 64-bit
/// cap is a total function over Goldilocks (every element has a single-limb
/// representative), so this always answers, and the answer is `64 − leading_zeros`
/// of that integer.
pub fn required_mantissa_bits(vals: &[B], frac: Frac) -> u32 {
    use rayon::prelude::*;
    let p2 = crate::wide::pow2::<B>(frac.0 as i32);
    // A max over `u32` is order-free, so the parallel reduction is exact.
    vals.par_chunks(1 << 14)
        .map(|c| {
            let mut w = 0u32;
            for &v in c {
                // Cap 64 is deliberately VACUOUS here — that is the point. This is a
                // measurement, not a check; the check is the caller's `check_headroom`.
                if let Some((_, m)) = crate::wide::decompose_exact_dyadic_at::<B>(v, p2, 64) {
                    w = w.max(64 - m.max(1).leading_zeros());
                } else {
                    w = w.max(64);
                }
            }
            w
        })
        .max()
        .unwrap_or(0)
}

/// Guard a buffer's budget BEFORE anything downstream tries to decode it, then
/// tighten. This is the ordering fix the review asked for.
///
/// # Why the order matters (review item 1b)
///
/// The chain used to be: [`tighten`] → declare the frac → `cast_resident`. An
/// over-budget buffer therefore died three frames later inside
/// `gpu_pipeline::cast_resident` with `RoundingViolation`, whose diagnosis reads
/// *"the declaration is N TOO COARSE — thread the analytic frac"* — i.e. it
/// blamed the exponent THREADING, which by then is correct, for a
/// REPRESENTATION-budget failure whose fix is a renormalisation. Blame at the
/// wrong layer is how "tweak the constants" kept looking plausible.
///
/// So the budget is measured first, at the analytic frac, uncapped:
///
/// * over 62 bits → panic naming the §2.2 escape hatch, with a buffer-wide
///   dataflow diagnosis attached so a WRONG-EXPONENT buffer (whose elements are
///   pseudo-random and therefore also ~64 bits wide) is distinguishable from a
///   genuinely wide one;
/// * within 4 bits of 62 → the `[DYADIC]` margin warning, once per process;
/// * otherwise silent.
///
/// Only then does it tighten — which, `need <= 62` having been established,
/// cannot fail for a correct analytic chain. `Err` therefore means the chain
/// itself is wrong, and the caller's panic message is the right one to show.
/// # Which mantissa the 62 bits are about — the correction
///
/// A first version of this guard measured [`required_mantissa_bits`] at the
/// ANALYTIC frac and panicked on that. That is the wrong quantity, and it turns a
/// loose bound into a fake wall: the real checkpoint reported "63 bits against
/// 62" for a buffer that was entirely representable, because the analytic bound
/// sat well above the truth and every one of those fracs is a mantissa bit the
/// buffer does not actually carry. What must fit 62 bits is the mantissa at the
/// frac the cast DECLARES, i.e. AFTER tightening. The analytic decode is only the
/// mechanism for finding that frac, and it merely has to not wrap.
///
/// So, in the integer domain (§2.4), one pass:
///
/// 1. read `(need, drop)` at `analytic` with a 64-bit cap — total over Goldilocks
///    and exact for anything legally declarable here ([`integer_reading`]);
/// 2. the declared frac is `analytic − drop`, and its mantissa is exactly
///    `need − drop`, because tightening divides every mantissa by one `2^drop`;
/// 3. charge `need − drop` against [`MANTISSA_BITS`];
/// 4. FAIL CLOSED: every element must actually decode at the frac about to be
///    declared, under the real 62-bit cap.
///
/// Step 4 is why this is not merely a laxer [`tighten`]. `tighten` refuses when
/// the buffer does not fit 62 bits AT `analytic`, which conflates a loose bound
/// with a wrong one; this refuses exactly when the DECLARATION would not decode,
/// which is the condition that actually matters downstream.
pub fn guard_budget(tag: &str, vals: &[B], analytic: Frac) -> Result<Frac, String> {
    let Some((need, drop)) = integer_reading(vals, analytic) else {
        return Ok(Frac::ZERO); // all-zero buffer — `tighten`'s answer too
    };
    let f = Frac(analytic.0 - drop);
    let declared_bits = need - drop;
    if declared_bits > MANTISSA_BITS {
        panic_over_budget(tag, declared_bits, &over_budget_diagnosis(vals, analytic, f, drop));
    }
    check_headroom(tag, declared_bits);
    decode_check(vals, f).map_err(|e| {
        let DecodeError::NotRepresentable { index, .. } = e;
        format!(
            "{tag}: element {index} does not decode at the frac this site is about to declare \
             ({}), tightened from the analytic {} — the ANALYTIC EXPONENT IS WRONG UPSTREAM; \
             chase the declaration, no renormalisation helps",
            f.0, analytic.0,
        )
    })?;
    Ok(f)
}

/// Named budget report for one intermediate buffer, under `ZKML_FRAC_TRACE`.
/// HEURISTIC — [`buffer_budget`] is a scan; see [`min_mantissa_frac`].
pub fn trace_buffer(tag: &str, vals: &[B]) {
    if !crate::runtime::flag("ZKML_FRAC_TRACE") {
        return;
    }
    let (f, m, off) = buffer_budget(vals, 62);
    eprintln!(
        "[FRACBUF] {tag} n={} shared_frac={f} shared_mantissa_bits={m} offgrid={off} \
         budget={MANTISSA_BITS} {}",
        vals.len(),
        if m > MANTISSA_BITS { "OVER" } else { "ok" }
    );
}

/// The REAL-VALUED reading of a buffer at a KNOWN frac, under `ZKML_FRAC_TRACE`:
/// `max|v|`, the RMS, and their ratio in bits.
///
/// [`trace_buffer`] reports the ENCODING (frac / mantissa bits); this reports the
/// NUMBERS. The distinction is the whole of the wall-#4 diagnosis: a buffer can
/// be over the mantissa budget either because its values are large (`max` grows)
/// or because they are finely granular (`frac` grows), and the two have opposite
/// cures. `crest = log2(max/rms)` separates a uniformly-large tensor from one
/// with a few massive outlier channels — the shape real Llama residual streams
/// actually have.
pub fn trace_magnitude(tag: &str, vals: &[B], frac: Frac) {
    if !crate::runtime::flag("ZKML_FRAC_TRACE") {
        return;
    }
    let (mut max, mut sq, mut n, mut offgrid) = (0f64, 0f64, 0usize, 0usize);
    let scale = 2f64.powi(-(frac.0 as i32));
    for &v in vals {
        match crate::wide::decompose_exact_dyadic::<B>(v, frac.0, 64) {
            Some((_, m)) => {
                let a = m as f64 * scale;
                max = max.max(a);
                sq += a * a;
                n += 1;
            }
            None => offgrid += 1,
        }
    }
    let rms = if n > 0 { (sq / n as f64).sqrt() } else { 0.0 };
    eprintln!(
        "[MAG] {tag} n={} frac={} max=2^{:.1} ({max:.3e}) rms=2^{:.1} ({rms:.3e}) \
         crest={:.1} bits offgrid={offgrid}",
        vals.len(),
        frac.0,
        max.max(f64::MIN_POSITIVE).log2(),
        rms.max(f64::MIN_POSITIVE).log2(),
        (max / rms.max(f64::MIN_POSITIVE)).log2(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use crate::fp8::Fp8;
    use ark_std::{test_rng, UniformRand};

    /// **THE CLOSED FORM IS THE SHIFT LOOP.** `operand_frac` used to answer with
    /// a `while` of up to 55 trips and now answers with two `ilog2`s; the two must
    /// agree on EVERY input, because the value is a declared exponent the verifier
    /// holds a proof to by equality — a single divergent answer is a wrong verdict,
    /// not a slow one.
    ///
    /// Exhaustive where exhaustive is possible (every power of two and its two
    /// neighbours, both saturation thresholds, the whole `max_mag < 2^64` range's
    /// boundaries) and randomised over 200 000 magnitudes on top.
    #[test]
    fn operand_frac_is_the_shift_loop() {
        fn loop_form<T: Dyadic>(max_mag: u64) -> u32 {
            if max_mag == 0 {
                return 0;
            }
            let (sat_m, sat_k) = T::max_dyadic();
            if sat_k < 0 || sat_k > 96 {
                return 0;
            }
            let sat = (sat_m as u128) << sat_k;
            let mut f = 0u32;
            while (max_mag as u128) > (sat << f) {
                f += 1;
            }
            f
        }
        let mut cases: Vec<u64> = vec![0, 1, 2, 3, u64::MAX, u64::MAX - 1];
        for b in 0..64u32 {
            let p = 1u64 << b;
            cases.extend([p.wrapping_sub(1), p, p.wrapping_add(1)]);
        }
        // The fp8 threshold `15·2^5 = 480` and the bf16 one `255·2^120`, exactly
        // and either side.
        for (m, k) in [Fp8::max_dyadic(), Bf16::max_dyadic()] {
            let sat = (m as u128) << k;
            for d in [-1i128, 0, 1] {
                let v = sat as i128 + d;
                if (0..=(u64::MAX as i128)).contains(&v) {
                    cases.push(v as u64);
                }
            }
        }
        let mut rng = test_rng();
        for _ in 0..200_000 {
            cases.push(u64::rand(&mut rng));
        }
        for &m in &cases {
            assert_eq!(operand_frac::<Fp8>(m), loop_form::<Fp8>(m), "fp8 at max_mag={m}");
            assert_eq!(operand_frac::<Bf16>(m), loop_form::<Bf16>(m), "bf16 at max_mag={m}");
            assert_eq!(
                operand_frac::<crate::fp32::Fp32>(m),
                loop_form::<crate::fp32::Fp32>(m),
                "fp32 at max_mag={m}"
            );
            assert_eq!(
                operand_frac::<crate::fp16::Fp16>(m),
                loop_form::<crate::fp16::Fp16>(m),
                "fp16 at max_mag={m}"
            );
        }
    }

    /// GATE: the FUSED `scaled_weight_leaf_frac` is exactly the composition it
    /// replaces, `leaf_frac(&scaled_weight_field(w, s))`.
    ///
    /// The composition is the definition; the fused form exists only to avoid
    /// materialising one field element per weight (134 MiB per MLP tensor at real
    /// 1B dims) purely to scan and drop it. Any divergence between them is a
    /// silent change to a declared leaf frac, which surfaces as
    /// `VERIFIED=false` several arguments later rather than as a panic here —
    /// so it is checked directly, over both the serial and the parallel arm and
    /// over scales in both directions.
    #[test]
    fn the_fused_leaf_frac_is_the_composition_it_replaces() {
        let mut rng = test_rng();
        // Both sides of `PAR_MIN`, so the parallel arm is actually exercised.
        for n in [1usize, 7, crate::stark::requant_ext::PAR_MIN, crate::stark::requant_ext::PAR_MIN + 129] {
            let w: Vec<Fp8> = (0..n).map(|_| Fp8::quantize(f64::from(u8::rand(&mut rng)) / 32.0 - 4.0)).collect();
            for s in [-3i32, -1, 0, 1, 5] {
                let fused = scaled_weight_leaf_frac(&w, s);
                let composed = leaf_frac(&scaled_weight_field(&w, s));
                assert_eq!(fused, composed, "n={n} s={s}");
            }
        }
        // The all-zero tensor is the degenerate input where the two could most
        // easily differ, since zero contributes the identity of the `min`.
        let zeros = vec![Fp8::quantize(0.0); 3 * crate::stark::requant_ext::PAR_MIN];
        assert_eq!(
            scaled_weight_leaf_frac(&zeros, 2),
            leaf_frac(&scaled_weight_field(&zeros, 2)),
            "an all-zero tensor must read the same both ways"
        );
    }

    /// GATE for the three rayon conversions in this module: each is compared
    /// against a VERBATIM re-implementation of the loop it replaced, over a
    /// buffer comfortably past `PAR_MIN` so the parallel arm is the one that
    /// runs. Byte equality, not "equal up to associativity" — `min`/`max` over
    /// `u32` and a per-element map have no reassociation to argue about, and
    /// this is the check that says so out loud.
    #[test]
    fn the_parallel_leaf_scans_are_byte_equal_to_the_serial_loops() {
        let mut rng = test_rng();
        let n = 4 * crate::stark::requant_ext::PAR_MIN + 7; // past PAR_MIN, not a power of two
        let w: Vec<Fp8> = (0..n).map(|_| Fp8::quantize(f64::rand(&mut rng) * 4.0 - 2.0)).collect();
        let qf = |v: &[Fp8]| {
            v.iter()
                .map(|q| {
                    let (_, m, k) = q.dyadic();
                    if m != 0 && k < 0 {
                        (-k) as u32
                    } else {
                        0
                    }
                })
                .max()
                .unwrap_or(0)
        };

        for s in [0i32, 3, -5] {
            // --- scaled_weight_field: the serial `iter().map().collect()` ---
            let want: Vec<B> = if s == 0 {
                w.iter().map(|q| q.to_field::<B>()).collect()
            } else {
                let inv = crate::wide::pow2::<B>(-s);
                w.iter().map(|q| q.to_field::<B>() * inv).collect()
            };
            assert_eq!(
                scaled_weight_field(&w, s),
                want,
                "scaled_weight_field must be element-for-element the serial map (s={s})"
            );

            // --- leaf_frac: the serial `for` with the running `min` ---
            let mut drop = LEAF_FRAC_MAX;
            let mut ok = true;
            for &v in &want {
                if v.is_zero() {
                    continue;
                }
                match crate::wide::decompose_exact_dyadic::<B>(v, LEAF_FRAC_MAX, LEAF_MAG_MAX) {
                    Some((_, m)) => {
                        if m != 0 {
                            drop = drop.min(m.trailing_zeros());
                        }
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            let want_leaf = ok.then(|| Frac(LEAF_FRAC_MAX - drop));
            assert_eq!(leaf_frac(&want), want_leaf, "leaf_frac must agree with the serial scan (s={s})");
        }

        // --- quantized_frac: the serial `iter().map().max()`, both arms ---
        assert_eq!(quantized_frac(&w), Frac(qf(&w)), "quantized_frac must agree with the serial max");
        assert_eq!(quantized_frac(&w[..3]), Frac(qf(&w[..3])), "the short (serial) arm must agree too");
        assert_eq!(quantized_frac::<Fp8>(&[]), Frac(0), "an empty buffer is still Frac(0)");
        assert_eq!(leaf_frac(&[]), Some(Frac::ZERO), "an empty buffer is still Frac::ZERO");
    }

    /// F10 (red-team sweep, 2026-08-03): the `[DYADIC]` warn latch was a single
    /// process-global `AtomicBool`, so the FIRST site within
    /// `HEADROOM_WARN_BITS` of the budget printed and every later site — even a
    /// strictly TIGHTER one — was silenced for the run's lifetime. Two session
    /// scripts read the presence/absence of that line as the budget signal.
    ///
    /// Asserted on the latch directly rather than by capturing stderr: the
    /// latch IS the defect, and `headroom_warn_is_new` returns exactly the
    /// predicate the `eprintln!` is gated on.
    #[test]
    fn the_dyadic_warn_latch_is_per_site_not_global() {
        // Tags unique to this test, so a parallel test run cannot collide.
        let (a, b) = ("f10.site.alpha", "f10.site.beta");
        assert!(headroom_warn_is_new(a), "first sighting of a site must warn");
        assert!(!headroom_warn_is_new(a), "the same site must not warn twice");
        // THE REGRESSION: with one global bool this was false, and a tighter
        // second site printed nothing.
        assert!(headroom_warn_is_new(b), "a DIFFERENT site must still warn after the first one has");
        assert!(!headroom_warn_is_new(b));
        // ...and the first site stays de-duplicated (the point of the latch).
        assert!(!headroom_warn_is_new(a));
    }

    // -----------------------------------------------------------------------
    // WALL #4 — the row scale's per-site exponent.
    // -----------------------------------------------------------------------

    /// The OLD rule, kept only so the gates below can state the contrast they
    /// exist to pin: one GLOBAL frac `k`, `rm_i = round(2^k/rms_i)` clamped at 1.
    /// Below `rms = 2^k` it is fine; above it, `rm` clamps and the "normalizer"
    /// is just the constant `2^-k`.
    fn pinned_row_scale(rms: f64, k: u32) -> f64 {
        let rm = ((2f64.powi(k as i32) / rms).round().max(1.0) as u64 | 1) as f64;
        rm * 2f64.powi(-(k as i32))
    }

    fn derived_row_scale(rms: f64, target_bits: u32) -> f64 {
        let k = row_scale_frac(&[rms], target_bits).expect("a single row always has a k");
        let rm = ((2f64.powi(k.0 as i32) / rms).round().max(1.0) as u64 | 1) as f64;
        rm * 2f64.powi(-(k.0 as i32))
    }

    /// **WALL #4, THE RULE.** A derived row scale normalizes its row to within
    /// `2^-target_bits` of 1 — at ANY activation magnitude, which is the whole
    /// point: the residual stream's rms grows with depth, and a scale that cannot
    /// follow it stops being a normalizer.
    ///
    /// MUTATION CHECK, executed here rather than described: `pinned_row_scale` IS
    /// the pre-fix rule, and the second clause measures how far off it goes. At
    /// the real checkpoint's measured layer-0 MLP site (`rms = 1.08e4`, `k = 6`)
    /// it is 169x too large, which is the overshoot that compounded with depth.
    #[test]
    fn a_derived_row_scale_normalizes_at_every_magnitude_and_a_pinned_one_does_not() {
        let target = ROW_SCALE_TARGET_BITS;
        let tol = 2f64.powi(-(target as i32));
        // Five decades below 1 to nine above — the span the residual actually
        // covers between a bf16 token embedding and layer 15 of the real model.
        for e in -20i32..=40 {
            let rms = 2f64.powi(e) * 1.37; // off-grid, so no power-of-two luck
            let got = derived_row_scale(rms, target) * rms;
            assert!(
                (got - 1.0).abs() <= tol,
                "derived row scale at rms 2^{e}: normalized to {got}, not 1 +- {tol}"
            );
        }
        // …and the rule it replaces, at the site that was measured to fail.
        let pinned = pinned_row_scale(1.08e4, 6) * 1.08e4;
        assert!(
            pinned > 100.0,
            "the PINNED rule must still be broken at the measured real-checkpoint \
             site (rms 1.08e4, k=6) or this gate has stopped testing anything — \
             normalized to {pinned}"
        );
    }

    /// The exponent is a MONOTONE, EXPLICIT function of the magnitude: one more
    /// binade of rms costs exactly one more frac. That is what makes it a public
    /// per-site exponent rather than a tuning dial, and it is what the budget
    /// arithmetic in `resident::model::sound::validate_exponents` is entitled to
    /// assume when it recomputes `n1 = rowscale(x_frac, leaf_frac(r))`.
    #[test]
    fn the_row_scale_exponent_tracks_the_magnitude_one_bit_per_binade() {
        let t = ROW_SCALE_TARGET_BITS;
        let mut last = row_scale_frac(&[2f64.powi(-20)], t).unwrap().get();
        for e in -19i32..=40 {
            let k = row_scale_frac(&[2f64.powi(e)], t).unwrap().get();
            assert!(k >= last, "the exponent must not go DOWN as rms goes up (2^{e})");
            assert!(k <= last + 1, "one binade of rms may cost at most one frac (2^{e})");
            last = k;
        }
    }

    /// The shared exponent is set by the row that needs it most, and every row
    /// keeps at least the target — including in a tensor whose rows span decades,
    /// which is what a sequence of real tokens looks like.
    #[test]
    fn one_shared_exponent_serves_rows_that_span_decades() {
        let t = ROW_SCALE_TARGET_BITS;
        let rms = [1.0e-3, 7.0, 4.4e6, 3.1e2];
        let k = row_scale_frac(&rms, t).expect("a k exists for this spread");
        for &r in &rms {
            let rm = (2f64.powi(k.0 as i32) / r).round();
            assert!(
                rm >= (1u64 << t) as f64,
                "row rms {r} gets only {rm} at the shared exponent {} — under the \
                 {t}-bit target",
                k.0
            );
        }
        // And it is the SMALLEST such exponent: one less starves the worst row.
        assert!(k.0 > 0);
        let starved = rms
            .iter()
            .any(|&r| (2f64.powi(k.0 as i32 - 1) / r).round() < (1u64 << t) as f64);
        assert!(starved, "the exponent {} is not minimal", k.0);
    }

    /// `rmsnorm_row_scales` is the thing the harness actually calls: it must
    /// produce a class-1 dyadic LEAF whose exponent is exactly the derived one,
    /// because both the forward and the verifier read it back with `leaf_frac`
    /// and an off-by-one there is a silent wrong-exponent bug.
    #[test]
    fn derived_row_scales_are_a_leaf_at_exactly_the_derived_exponent() {
        // Four rows of eight, at wildly different magnitudes, on the bf16 grid.
        let (rows, cols) = (4usize, 8usize);
        let frac = Frac(12);
        let x: Vec<B> = (0..rows * cols)
            .map(|i| {
                let mag = (1u64 << (3 * (i / cols))) * (17 + (i % cols) as u64);
                crate::wide::fixed_point_to_field::<B>(i % 3 == 0, mag, frac.0)
            })
            .collect();
        let (r, k) = rmsnorm_row_scales(&x, frac, rows, cols, ROW_SCALE_TARGET_BITS);
        assert_eq!(r.len(), rows);
        assert_eq!(
            leaf_frac(&r),
            Some(k),
            "leaf_frac(r) must equal the derived exponent EXACTLY — the forward's \
             `rowscale(x_frac, leaf_frac(r))` and the verifier's recomputation both \
             depend on it"
        );
        // …and it really normalizes each row.
        let rms = row_rms(&x, frac, rows, cols);
        for (i, &ri) in r.iter().enumerate() {
            let (_, m) = crate::wide::decompose_exact_dyadic::<B>(ri, k.0, 62).expect("dyadic");
            let got = m as f64 * 2f64.powi(-(k.0 as i32)) * rms[i];
            assert!(
                (got - 1.0).abs() <= 2f64.powi(-(ROW_SCALE_TARGET_BITS as i32)),
                "row {i} (rms {}) normalized to {got}",
                rms[i]
            );
        }
    }

    /// `target_bits == 0` is the historical fixture — RMSNorm as the IDENTITY.
    /// Every pre-rework budget measurement was taken there and several gates still
    /// depend on it, so it must stay bit-exact.
    #[test]
    fn target_bits_zero_is_still_the_identity_normalizer() {
        let x: Vec<B> = (0..16).map(|i| B::from(i as u64 + 1)).collect();
        let (r, k) = rmsnorm_row_scales(&x, Frac(3), 4, 4, 0);
        assert_eq!(k, Frac::ZERO);
        assert!(r.iter().all(|&v| v == B::from(1u64)), "r must be exactly 1");
    }

    /// A0's gate: for real fp8×fp8 GEMMs and bf16 hadamards, the ANALYTIC frac
    /// decodes every element with a mantissa inside the 62-bit budget.
    ///
    /// This is the property the whole of part A rests on — if the analytic frac
    /// did not decode, threading it would be impossible and the plan would be
    /// wrong.
    #[test]
    fn analytic_frac_decodes_every_element_under_62_bits() {
        let mut rng = test_rng();
        let k = 64usize;
        for _ in 0..8 {
            // fp8 x fp8 GEMM row: sum of k products, all at f_a + f_b.
            let a: Vec<Fp8> = (0..k).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 0.5)).collect();
            let b: Vec<Fp8> = (0..k).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 0.5)).collect();
            let fa = Frac(format_max::<Fp8>().0);
            let fb = Frac(format_max::<Fp8>().0);
            let acc: B = a
                .iter()
                .zip(&b)
                .map(|(x, y)| x.to_field::<B>() * y.to_field::<B>())
                .fold(B::from(0u64), |s, t| s + t);
            let f_out = mul(fa, fb);
            let dec = decode_at(&[acc], f_out).expect("the analytic frac must decode a GEMM output");
            assert!(dec[0].1 < 1u64 << MANTISSA_BITS, "mantissa inside the budget");

            // bf16 hadamard.
            let u = Bf16::quantize(f64::rand(&mut rng) - 0.5);
            let v = Bf16::quantize(f64::rand(&mut rng) - 0.5);
            let f_h = hadamard(format_max::<Bf16>(), format_max::<Bf16>());
            let prod = u.to_field::<B>() * v.to_field::<B>();
            let d = decode_at(&[prod], f_h).expect("the analytic frac must decode a hadamard");
            assert!(d[0].1 < 1u64 << MANTISSA_BITS);
        }
    }

    /// The grid floors are not invented here — they must agree with the
    /// quantizers, or every `cast_out` bound is wrong by construction.
    ///
    /// NOTE the bf16 subtlety, which cost me a wrong first version of this test:
    /// `format_max` is the finest GRANULARITY the format reaches, not the
    /// smallest representable value. BF16 flushes below `2^FTZ_EXP = 2^-14`
    /// (`bf16.rs:37`), so `Bf16::quantize(2^-21)` is ZERO — yet a normal value
    /// near `2^-14` carries 7 mantissa bits and so lands on the `2^-21` grid
    /// (`bf16.rs:32`: "every nonzero stream value is a normal with k >=
    /// FTZ_EXP - 7 = -21"). The frac bound is 21; the value 2^-21 is not
    /// representable on its own.
    #[test]
    fn format_max_matches_the_quantizers() {
        // FP8: 2^-9 IS representable standalone.
        assert_eq!(Fp8::quantize(2f64.powi(-9)).dequantize(), 2f64.powi(-9));
        assert_eq!(format_max::<Fp8>(), Frac(9));

        // BF16: 2^-21 alone flushes, but the grid at the FTZ boundary is 2^-21.
        assert_eq!(Bf16::quantize(2f64.powi(-21)).dequantize(), 0.0, "below FTZ");
        let at_boundary = 2f64.powi(-14) + 2f64.powi(-21);
        assert_eq!(
            Bf16::quantize(at_boundary).dequantize(),
            at_boundary,
            "a normal at the FTZ boundary resolves the 2^-21 grid exactly"
        );
        assert_eq!(format_max::<Bf16>(), Frac(21));
    }

    /// `decode_at` refuses a wrong frac — but only STATISTICALLY, and this test
    /// pins how weak the per-element guarantee actually is.
    ///
    /// # The correction this test encodes
    ///
    /// I first wrote this with ONE element and it FAILED: the aliased decode of
    /// `7·2^-9` at frac 4 came back `Ok` with mantissa 4035225265184440320,
    /// which is under `2^62`. That is not a fluke. An aliased value is
    /// `v·2^(f_true−f)`, i.e. essentially uniform in the centred range
    /// `[0, p/2)`, and `p/2 ≈ 2^62.99`, so
    ///
    /// ```text
    ///   P(a single aliased element passes a 2^62 cap) = 2^62 / (p/2) = 0.500
    /// ```
    ///
    /// A COIN FLIP. The cap can only be this weak because honest mantissas at
    /// real dims already reach 62 bits (measured), leaving a factor of 2 between
    /// "honest" and "anything at all". **A magnitude cap is therefore NOT the
    /// barrier against a mis-declared frac** — over a buffer of `n` elements it
    /// bites as `2^-n`, which is why it works in practice, but per element it is
    /// worthless.
    ///
    /// The real barrier is that the verifier COMPUTES the frac from the
    /// dataflow instead of accepting it (that is the whole point of this
    /// module). The cap is a secondary, statistical net. Anything that treats it
    /// as a primary check is relying on buffer size for its soundness.
    #[test]
    fn decode_at_refuses_a_wrong_frac_only_statistically() {
        // Per element: a coin flip, so a single element proves nothing.
        let one = crate::wide::fixed_point_to_field::<B>(false, 7, 9);
        assert!(decode_at(&[one], Frac(9)).is_ok(), "decodes at its own frac");

        // Over a BUFFER it bites: every element must alias-pass, at ~2^-1 each.
        let buf: Vec<B> =
            (1..=64u64).map(|m| crate::wide::fixed_point_to_field::<B>(false, 2 * m + 1, 9)).collect();
        assert!(decode_at(&buf, Frac(9)).is_ok(), "the honest frac decodes the whole buffer");
        assert!(
            decode_at(&buf, Frac(4)).is_err(),
            "a mis-declared frac must be refused across a buffer (~2^-64 to slip)"
        );

        // And pin the arithmetic behind the 0.500, so nobody re-derives it.
        let p_half: u128 = ((1u128 << 64) - (1u128 << 32) + 1) / 2;
        let cap: u128 = 1u128 << MANTISSA_BITS;
        assert!(
            cap * 2 > p_half && cap < p_half,
            "the cap sits within a factor of 2 of p/2 — that factor IS the per-element strength"
        );
    }

    /// The cap must be able to fire. At 63 or 64 it cannot over Goldilocks.
    #[test]
    fn the_mantissa_cap_is_not_vacuous() {
        assert_eq!(MANTISSA_BITS, 62, "63 and 64 are both vacuous over Goldilocks");
        // A value needing a 63-bit mantissa at frac 0 must be refused.
        let big = B::from((1u64 << 62) + 1);
        assert!(
            decode_at(&[big], Frac::ZERO).is_err(),
            "a mantissa at/over 2^62 must be refused"
        );
    }

    // -----------------------------------------------------------------------
    // DYADIC_REWORK.md gates.
    // -----------------------------------------------------------------------

    /// THE gate for §2.1. The deleted first-hit scan answers `f = 0` for about
    /// half of all genuine fractions over Goldilocks; the mantissa-MINIMISING
    /// scan answers the true frac for all of them. Same inputs, both mechanisms,
    /// side by side — because "the new one is better" is only meaningful against
    /// a measured alias rate.
    ///
    /// MUTATION CHECK: change `min_mantissa_frac` to `break` on its first hit
    /// (i.e. revert it to the old mechanism) and the `exact` assertion below
    /// fails on ~half the inputs.
    #[test]
    fn min_mantissa_scan_is_not_the_first_hit_scan() {
        let mut aliased = 0usize;
        let n = 256usize;
        for m in 1..=n as u64 {
            let k = 3 + (m % 17) as u32; // fracs 3..=19
            let odd = 2 * m + 1; // odd mantissa, so `k` really is the true frac
            let x = crate::wide::fixed_point_to_field::<B>(false, odd, k);

            // The DELETED mechanism: first `f` whose mantissa fits under 62 bits.
            let first_hit = (0..=62u32)
                .find(|&f| crate::wide::decompose_exact_dyadic::<B>(x, f, MANTISSA_BITS).is_some())
                .expect("some frac always fits");
            if first_hit != k {
                aliased += 1;
            }

            // The NEW mechanism: exact, every time.
            let (f, mb) = min_mantissa_frac(x, 62).expect("a true dyadic has a minimiser");
            assert_eq!(f, k, "mantissa-minimising scan must return the TRUE frac (m={odd} k={k})");
            assert_eq!(mb, 64 - odd.leading_zeros(), "and the true mantissa width");
        }
        // Pin the alias rate of the mechanism this rework deletes. It is a coin
        // flip, so anything in a wide band around n/2 is the honest expectation;
        // the point is that it is NOT ~0.
        assert!(
            aliased > n / 4,
            "the first-hit scan must be measurably aliased (got {aliased}/{n}) — if this ever \
             reads ~0 the test fixture stopped exercising genuine fractions"
        );
    }

    /// `tighten` returns the true shared exponent from an analytic upper bound,
    /// with one decompose per element and no search — and it is FAIL-CLOSED when
    /// the analytic bound is wrong.
    ///
    /// MUTATION CHECK: make `tighten` return `analytic` unchanged and the
    /// "recovers the true shared frac" assertion fails (13 ≠ 9).
    #[test]
    fn tighten_recovers_the_true_shared_frac_and_fails_closed() {
        // A buffer whose elements sit at fracs {9, 7, 5}: the shared frac is 9.
        let vals: Vec<B> = vec![
            crate::wide::fixed_point_to_field::<B>(false, 3, 9),
            crate::wide::fixed_point_to_field::<B>(true, 5, 7),
            crate::wide::fixed_point_to_field::<B>(false, 1, 5),
        ];
        // Any correct analytic bound must tighten to the same answer.
        for analytic in 9..=20u32 {
            assert_eq!(
                tighten(&vals, Frac(analytic)),
                Some(Frac(9)),
                "tighten must recover the true shared frac 9 from the bound {analytic}"
            );
        }
        // A bound BELOW the truth is not a bound: fail closed, do not invent one.
        assert_eq!(tighten(&vals, Frac(8)), None, "an analytic bound under the truth must refuse");
        // Agreement with the independent (scanning) mechanism.
        assert_eq!(observed_frac(&vals, 62), Some(Frac(9)));
        // All-zero buffer: frac 0, not a panic.
        assert_eq!(tighten(&[B::from(0u64); 4], Frac(7)), Some(Frac(0)));
    }

    /// `quantized_frac` must agree, element for element, with the hand-copied
    /// `*_finest_frac` twins it replaces — otherwise switching a call site to it
    /// silently changes a cast's declared exponent.
    #[test]
    fn quantized_frac_matches_the_hand_copied_twins() {
        fn twin<T: Dyadic>(v: &[T]) -> u32 {
            v.iter()
                .map(|q| {
                    let (_, m, k) = q.dyadic();
                    if m != 0 && k < 0 {
                        (-k) as u32
                    } else {
                        0
                    }
                })
                .max()
                .unwrap_or(0)
        }
        let mut rng = test_rng();
        for _ in 0..16 {
            let a: Vec<Fp8> =
                (0..64).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 0.25)).collect();
            let b: Vec<Bf16> =
                (0..64).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 0.25)).collect();
            assert_eq!(quantized_frac(&a).get(), twin(&a));
            assert_eq!(quantized_frac(&b).get(), twin(&b));
        }
        assert_eq!(quantized_frac::<Fp8>(&[]).get(), 0, "empty buffer is frac 0");
    }

    /// **THE `hst.fp8_frac` REDUCTION, PINNED — the ungated CPU model a device
    /// port would have to reproduce bit for bit.**
    ///
    /// `resident::model::faithful_inference::fp8_finest_frac` keys this call as
    /// `hst.fp8_frac`, and on 2026-09-23 that leaf was 25.8% of the wall of the
    /// RTX PRO 6000 lazy-mirror generation arm — second only to the GEMM. Before
    /// anyone ports it, the arithmetic has to be a WRITTEN-DOWN function rather
    /// than whatever `Fp8::dyadic` happens to do, and the reduction's SHAPE has
    /// to be pinned independently of the visiting order.
    ///
    /// Two halves, and they are separate claims:
    ///
    /// 1. **The per-element map, in closed form, over all 256 encodings.** An
    ///    `Fp8` code contributes `0` when it is a zero, `9` when it is a non-zero
    ///    SUBNORMAL (`exp == 0`, value `m·2^-9`), and `max(0, 10 − exp)` when it
    ///    is normal — the mantissa is IRRELEVANT for a normal, which is the part
    ///    a hand-written kernel gets wrong. This is `-k` of `Fp8::dyadic`'s
    ///    `(sign, m, k)` clamped at zero, said without calling it.
    ///
    ///    **THE GRID IS NOT TORCH'S.** `fp8.rs` is E4M3-*like* with no NaN
    ///    reservation: `MAX_EXP = 15`, `MAX_MANTISSA = 7`, so the top FINITE
    ///    magnitude is `15·2^5 = 480`, where `torch.float8_e4m3fn` reserves that
    ///    encoding for NaN and saturates at 448. A port that borrowed a CUDA
    ///    `__nv_fp8_e4m3` decode would mis-read exactly one code — and it is the
    ///    saturating one every clamped weight lands on.
    ///
    /// 2. **The reduction is an order-free `max`, so any block split is the same
    ///    answer.** `block_max_model` IS the device algorithm (per-block max,
    ///    then a max over block results); it is checked against the flat scan for
    ///    every block size against buffer lengths that straddle
    ///    [`crate::stark::requant_ext::PAR_MIN`], which is where `quantized_frac`
    ///    itself switches between its serial and `par_iter` arms.
    ///
    /// And the invariant the cheap fix rests on: the result is BOUNDED by
    /// [`format_max`], so a scan may stop the moment it sees a `9` (measured on
    /// the real 1B checkpoint: every one of the 1280 attention weight tensors
    /// reduces to 9, first attained at element 327 of 131 072 on average — see
    /// `docs/findings/fp8-frac-the-next-lever-2026-09-23.md`).
    ///
    /// MUTATION CHECK: drop the `m != 0` guard in `quantized_frac` and `+0`/`−0`
    /// score 9 instead of 0; use `mantissa` in the normal branch and the closed
    /// form separates immediately.
    #[test]
    fn the_fp8_frac_reduction_is_pinned_elementwise_and_under_every_block_split() {
        // (1) THE CLOSED FORM. No `dyadic()` on this side of the equation.
        let model_elem = |q: Fp8| -> u32 {
            if q.exp == 0 {
                if q.mantissa == 0 {
                    0
                } else {
                    9 // every non-zero subnormal is m·2^-9
                }
            } else {
                10u32.saturating_sub(q.exp as u32)
            }
        };
        let alphabet: Vec<Fp8> = (0..256u32)
            .map(|b| Fp8 { sign: b & 0x80 != 0, exp: ((b >> 3) & 0xF) as u8, mantissa: (b & 0x7) as u8 })
            .collect();
        for &q in &alphabet {
            assert_eq!(
                quantized_frac(&[q]).get(),
                model_elem(q),
                "fp8 code sign={} exp={} mant={} ({})",
                q.sign,
                q.exp,
                q.mantissa,
                q.dequantize()
            );
            assert!(
                model_elem(q) <= format_max::<Fp8>().get(),
                "no encoding may exceed the format's own bound"
            );
        }
        // THE NAMED GRID POINTS, including the one torch does not have.
        let fp8_max = Fp8 { sign: false, exp: 15, mantissa: 7 };
        assert_eq!(fp8_max.dequantize(), 480.0, "FP8_MAX is 480 here, NOT torch's 448");
        assert_eq!(Fp8::quantize(480.0), fp8_max, "and 480 is a VALUE, not a NaN encoding");
        assert_eq!(Fp8 { sign: false, exp: 15, mantissa: 6 }.dequantize(), 448.0);
        assert_eq!(quantized_frac(&[fp8_max]).get(), 0, "the top of the grid is an integer");
        let tiny = Fp8 { sign: false, exp: 0, mantissa: 1 };
        assert_eq!(tiny.dequantize(), 2f64.powi(-9), "the finest subnormal IS the format's floor");
        assert_eq!(quantized_frac(&[tiny]).get(), 9);
        assert_eq!(quantized_frac(&[Fp8::ZERO]).get(), 0, "+0 carries no grid");
        assert_eq!(quantized_frac(&[Fp8 { sign: true, exp: 0, mantissa: 0 }]).get(), 0, "and -0");
        // The whole alphabet at once: 9, reached from the subnormals.
        assert_eq!(quantized_frac(&alphabet).get(), format_max::<Fp8>().get());

        // (2) THE BLOCK REDUCTION — the device algorithm, order-free.
        fn block_max_model(v: &[Fp8], block: usize, elem: &dyn Fn(Fp8) -> u32) -> u32 {
            v.chunks(block).map(|c| c.iter().map(|&q| elem(q)).max().unwrap_or(0)).max().unwrap_or(0)
        }
        let par_min = crate::stark::requant_ext::PAR_MIN;
        let mut rng = test_rng();
        // Buffers that straddle the serial/parallel switch and are NOT multiples
        // of the block sizes below, so every split has a ragged tail.
        for len in [0usize, 1, 7, 63, par_min - 1, par_min, par_min + 1, 3 * par_min + 13] {
            // COARSE data (no subnormal, so the answer is not trivially 9) and
            // FULL-RANGE data in the same sweep: a reduction that saturates on
            // every input pins nothing.
            for coarse in [true, false] {
                let v: Vec<Fp8> = (0..len)
                    .map(|_| {
                        let b = u32::rand(&mut rng) & 0xFF;
                        let mut q = Fp8 {
                            sign: b & 0x80 != 0,
                            exp: ((b >> 3) & 0xF) as u8,
                            mantissa: (b & 0x7) as u8,
                        };
                        if coarse && q.exp < 11 {
                            q.exp = 11 + (q.exp % 5); // frac 0 everywhere
                        }
                        q
                    })
                    .collect();
                let flat = quantized_frac(&v).get();
                assert_eq!(flat, block_max_model(&v, 1, &model_elem), "len={len} coarse={coarse}");
                for block in [1usize, 2, 3, 31, 32, 256, 1024, par_min] {
                    assert_eq!(
                        flat,
                        block_max_model(&v, block, &model_elem),
                        "a block split changed the answer: len={len} block={block} coarse={coarse}"
                    );
                }
                assert!(flat <= format_max::<Fp8>().get(), "the early-exit bound must hold");
                if coarse && len > 0 {
                    assert_eq!(flat, 0, "the coarse fixture must NOT saturate, or it pins nothing");
                }
            }
        }
    }

    /// The budget report must charge the SHARED lift, not the per-element minima
    /// — the distinction that made the old reports look survivable.
    ///
    /// MUTATION CHECK: revert `buffer_budget` to `max_i mantissa_bits(own frac)`
    /// and this reads 3 bits instead of 43.
    #[test]
    fn buffer_budget_charges_the_shared_lift() {
        // A coarse-and-large element next to a fine-and-small one: exactly the
        // `x2 + mlp_out` shape.
        let coarse = crate::wide::fixed_point_to_field::<B>(false, 5, 3); // 5·2^-3, 3 bits
        let fine = crate::wide::fixed_point_to_field::<B>(false, 1, 43); // 2^-43, 1 bit
        let (f, m, off) = buffer_budget(&[coarse, fine], 62);
        assert_eq!(off, 0);
        assert_eq!(f, 43, "the shared frac is the finest element's");
        // 5·2^-3 at frac 43 is 5·2^40 — 43 bits, not 3.
        assert_eq!(m, 43, "the coarse element must be charged its LIFT to the shared frac");
    }


    /// The fact that makes over-declaring an exponent SAFE, and the reason the
    /// resident forward and its independent reference may use different
    /// mechanisms without diverging bit-for-bit.
    ///
    /// `Dyadic::quantize_dyadic(sign, m, -f)` depends on `(m, f)` only through the
    /// real value `m·2^-f`: `quantize_fields` branches on
    /// `top = leading_pos(m) + exp2` and normalises `m`, both invariant under
    /// `(m, f) → (m·2^d, f+d)`. So **every valid declared frac produces the
    /// identical quantized output**, and a declaration that is coarser than the
    /// truth costs mantissa bits but never changes a value.
    ///
    /// MUTATION CHECK: assert against `m` alone instead of the rescaled pair (e.g.
    /// quantize `(m, f+d)` without scaling `m`) and every case fails — the test is
    /// not trivially true.
    #[test]
    fn cast_output_is_invariant_under_the_declared_frac() {
        let mut rng = test_rng();
        for _ in 0..64 {
            let m = (u64::rand(&mut rng) % (1 << 20)) + 1;
            let f = 5u32;
            for d in 0..12u32 {
                let (m2, f2) = (m << d, f + d);
                assert_eq!(
                    Fp8::quantize_dyadic(false, m, -(f as i32)),
                    Fp8::quantize_dyadic(false, m2, -(f2 as i32)),
                    "fp8 quantize must be invariant under an exact (mag, frac) rescale (m={m} d={d})"
                );
                assert_eq!(
                    Bf16::quantize_dyadic(true, m, -(f as i32)),
                    Bf16::quantize_dyadic(true, m2, -(f2 as i32)),
                    "bf16 quantize must be invariant under an exact (mag, frac) rescale"
                );
            }
        }
        // Sanity: the invariance is about EXACT rescales, not about the frac being
        // ignored. A frac shift WITHOUT the matching magnitude shift is a
        // different value, and must quantize differently.
        assert_ne!(
            Fp8::quantize_dyadic(false, 3, -5),
            Fp8::quantize_dyadic(false, 3, -6),
            "an unmatched frac shift IS a different value"
        );
    }

    // -----------------------------------------------------------------------
    // The adversarial review's reproducers, promoted from scratch to gates.
    // Each one FAILED against the reviewed tree; each names its mutation.
    // -----------------------------------------------------------------------

    /// GATE (review **R5**): `tighten` is fail-closed for EVERY element, not just
    /// the ones before the first odd mantissa.
    ///
    /// The reviewed version short-circuited (`if drop == 0 { break }`) the moment
    /// one element pinned the frac, so every later element went unchecked and a
    /// buffer that does not decode at `analytic` came back `Some(analytic)`. The
    /// caller then declared that frac at a cast and the run died three frames
    /// downstream in `gpu_pipeline::cast_resident`, blaming the exponent
    /// threading for a decode failure the contract promised to catch here.
    ///
    /// The order-dependence is the tell and is asserted directly: a fail-closed
    /// predicate over a set cannot depend on the order of the set.
    ///
    /// MUTATION CHECK: restore `if drop == 0 { break; }` inside `tighten`'s loop
    /// and the first assertion fails (`Some(Frac(10))` instead of `None`).
    #[test]
    fn r5_tighten_is_fail_closed_for_every_element_not_just_the_prefix() {
        // Element 0: odd mantissa at the analytic frac -> pins `drop` to 0.
        let a = crate::wide::fixed_point_to_field::<B>(false, 3, 10);
        // Element 1: a genuine dyadic at frac 11, i.e. it does NOT decode at 10.
        let b = crate::wide::fixed_point_to_field::<B>(false, 5, 11);
        assert!(
            crate::wide::decompose_exact_dyadic::<B>(b, 10, MANTISSA_BITS).is_none(),
            "control: element 1 really does not decode at frac 10"
        );
        assert_eq!(
            tighten(&[a, b], Frac(10)),
            None,
            "an undecodable element BEHIND the frac-pinning one must still fail closed"
        );
        // Order-independence: the same buffer, reversed, must give the same answer.
        assert_eq!(tighten(&[b, a], Frac(10)), None, "and the answer must not depend on order");
        // Control: with both elements decodable the frac is still the true one.
        let c = crate::wide::fixed_point_to_field::<B>(false, 5, 9);
        assert_eq!(tighten(&[a, c], Frac(10)), Some(Frac(10)));
    }

    /// GATE (review **R6**): the same defect at a realistic shape — one early odd
    /// element must not hide an arbitrarily long tail of finer ones.
    ///
    /// MUTATION CHECK: restore the `break` and this reads `Some(Frac(12))` with
    /// 1023 elements never decoded.
    #[test]
    fn r6_tighten_does_not_hide_a_tail_behind_one_odd_element() {
        let mut vals = vec![crate::wide::fixed_point_to_field::<B>(false, 7, 12)];
        for i in 1..1024u64 {
            vals.push(crate::wide::fixed_point_to_field::<B>(
                i % 2 == 0,
                2 * i + 1,
                13 + (i % 5) as u32,
            ));
        }
        assert_eq!(tighten(&vals, Frac(12)), None, "1023 undecodable elements must not hide");
        // ...and `decode_at`, the independent mechanism, agrees.
        assert!(decode_at(&vals, Frac(12)).is_err());
        // Control: at a bound that IS an upper bound, tighten answers the truth.
        assert_eq!(tighten(&vals, Frac(20)), Some(Frac(17)));
    }

    /// GATE (T10): [`realized_frac`] is [`quantized_frac`] with the mantissa
    /// REDUCED, and the two really do come apart.
    ///
    /// This is the distinction whose absence false-rejected an honest training
    /// step (`resident::model::train_sound::tests::an_all_even_activation_is_not_refused`).
    /// The gate asserts, over the WHOLE 256-value `Fp8` alphabet:
    ///
    /// * the invariant `realized_frac <= quantized_frac`, elementwise and
    ///   buffer-wise;
    /// * that they are NOT the same function — an all-even buffer separates
    ///   them, and by how much is asserted, not just that it is nonzero;
    /// * that `realized_frac` agrees with [`leaf_frac`] on the field images,
    ///   which is the property the verifier's derivation relies on: the prover
    ///   computes the realized frac in the FIELD domain
    ///   (`resident::model::train_sound::activation_frac`), the verifier computes
    ///   it in the FORMAT domain off a cast reveal, and the two must be the same
    ///   number or the equality row is a liveness bug again.
    ///
    /// MUTATION CHECK: drop the `m.trailing_zeros()` term from `realized_frac`
    /// (i.e. make it `quantized_frac`) and the separation and `leaf_frac` arms
    /// both go red; the invariant arm stays green, which is why it is not the
    /// only arm.
    #[test]
    fn t10_realized_frac_is_quantized_frac_with_the_mantissa_reduced() {
        use crate::dyadic::Dyadic;
        use crate::fp8::Fp8;

        // The whole alphabet, one element at a time.
        let all: Vec<Fp8> = (0..256u32).map(Fp8::from_bits).collect();
        for &q in &all {
            let (r, a) = (realized_frac(&[q]).get(), quantized_frac(&[q]).get());
            assert!(r <= a, "{q:?}: realized {r} > alphabet {a}");
            // …and it is the FIELD answer, which is what makes the verifier's
            // format-domain derivation and the prover's field-domain one agree.
            let f = q.to_field::<B>();
            if !f.is_zero() {
                assert_eq!(
                    leaf_frac(&[f]),
                    Some(Frac(r)),
                    "{q:?}: realized_frac disagrees with leaf_frac on the field image"
                );
            }
        }
        // Buffer-wise: both are a max over elements, so the invariant survives.
        assert!(realized_frac(&all).get() <= quantized_frac(&all).get());
        assert_eq!(
            leaf_frac(&all.iter().map(|q| q.to_field::<B>()).collect::<Vec<_>>()),
            Some(realized_frac(&all)),
            "on a whole buffer too"
        );

        // THE SEPARATION. `1.0` is `8·2^-3` in the Fp8 encoding: three spare
        // factors of two, so the alphabet scores 3 and the realization scores 0.
        let one = Fp8::quantize(1.0);
        assert_eq!(one.dyadic(), (false, 8, -3), "the encoding this gate is about");
        assert_eq!(quantized_frac(&[one]).get(), 3, "the ALPHABET's grid");
        assert_eq!(realized_frac(&[one]).get(), 0, "the value's REALIZED frac");

        // An all-even buffer — the executed defect's shape. Halving every value
        // of a buffer raises both fracs by one, so the GAP is what carries the
        // information, and it is the gap the RMSNorm's `in_frac` must not lose.
        let evens: Vec<Fp8> = [1.0, 2.0, 4.0, 0.5].iter().map(|&x| Fp8::quantize(x)).collect();
        assert_eq!(
            (realized_frac(&evens).get(), quantized_frac(&evens).get()),
            (1, 4),
            "an all-even buffer separates the two by the spare factors of two it carries"
        );
        // …and the equality clause: an odd mantissa closes the gap only if it is
        // ON THE FINEST GRID. Both functions are a max over elements, so an odd
        // element below the max is invisible to it. `evens`'s alphabet max comes
        // from `0.5 = 8·2^-4`, so it takes an odd element at frac 4 to close it.
        assert_eq!(Fp8::quantize(1.125).dyadic(), (false, 9, -3), "odd, but at grid 3");
        let mut odd_below = evens.clone();
        odd_below.push(Fp8::quantize(1.125));
        assert_eq!(
            (realized_frac(&odd_below).get(), quantized_frac(&odd_below).get()),
            (3, 4),
            "an odd mantissa BELOW the finest grid does not close the gap"
        );
        assert_eq!(Fp8::quantize(0.5625).dyadic(), (false, 9, -4), "odd, AT grid 4");
        let mut odd_at_max = evens.clone();
        odd_at_max.push(Fp8::quantize(0.5625));
        assert_eq!(
            realized_frac(&odd_at_max),
            quantized_frac(&odd_at_max),
            "an odd mantissa AT the finest grid makes the two agree"
        );

        // Zero is Frac::ZERO on both, not a refusal and not a max over nothing.
        assert_eq!(realized_frac(&[Fp8::ZERO]).get(), 0);
        assert_eq!(realized_frac::<Fp8>(&[]).get(), 0);
    }

    /// GATE (review **R2**): `leaf_frac` is fail-closed ABOVE the sound range.
    ///
    /// The reviewed version scanned `0..=LEAF_FRAC_MAX` for the mantissa-minimising
    /// frac. For a leaf whose true frac is 45 every scanned `f` is an alias, ~half
    /// of them clear a 62-bit cap, and the scan returned `Some(garbage)` — measured
    /// **200/200 aliased, 0 refusals**, which is precisely the first-hit-alias
    /// failure mode §2.1 claims to have deleted. It now decodes at the ceiling
    /// under [`LEAF_MAG_MAX`] and refuses.
    ///
    /// MUTATION CHECK: revert `leaf_frac` to `observed_frac(vals, LEAF_FRAC_MAX)`
    /// and the "must refuse" assertion fails on ~every input; raise `LEAF_MAG_MAX`
    /// to `MANTISSA_BITS` and it fails on ~half.
    #[test]
    fn r2_leaf_frac_is_fail_closed_above_leaf_frac_max() {
        let (mut refused, mut aliased) = (0usize, 0usize);
        let n = 200usize;
        for i in 1..=n as u64 {
            // True frac 45 > LEAF_FRAC_MAX = 40: outside the sound range.
            let x = crate::wide::fixed_point_to_field::<B>(false, 2 * i + 1, 45);
            match leaf_frac(&[x]) {
                None => refused += 1,
                Some(f) => {
                    assert_ne!(f.get(), 45, "45 is outside the range, so it cannot be recovered");
                    aliased += 1;
                }
            }
        }
        assert_eq!(
            (refused, aliased),
            (n, 0),
            "every out-of-range leaf must be REFUSED, not answered with an alias"
        );

        // Control: inside the range, the true frac comes back exactly — for a
        // single element and for a buffer (where the answer is the max).
        for k in 0..=LEAF_FRAC_MAX {
            let x = crate::wide::fixed_point_to_field::<B>(false, 3, k);
            assert_eq!(leaf_frac(&[x]), Some(Frac(k)), "in-range leaf at frac {k}");
        }
        let buf: Vec<B> = [(3u64, 9u32), (5, 7), (1, 21), (7, 3)]
            .iter()
            .map(|&(m, k)| crate::wide::fixed_point_to_field::<B>(m % 2 == 0, m, k))
            .collect();
        assert_eq!(leaf_frac(&buf), Some(Frac(21)), "the buffer's shared frac is the finest");
        assert_eq!(leaf_frac(&[B::from(0u64); 8]), Some(Frac::ZERO), "all-zero is frac 0");

        // The three REAL class-1 leaf shapes must all stay comfortably in range —
        // this is the precondition `LEAF_MAG_MAX` encodes, checked rather than
        // asserted in prose.
        let fp8s: Vec<B> = (0..64)
            .map(|i| Fp8::quantize((i as f64 - 32.0) / 64.0).to_field::<B>())
            .collect();
        assert!(leaf_frac(&fp8s).is_some(), "an fp8 weight slice is a leaf");
        let bf16s: Vec<B> = (0..64)
            .map(|i| Bf16::quantize((i as f64 - 32.0) / 512.0).to_field::<B>())
            .collect();
        assert!(leaf_frac(&bf16s).is_some(), "a bf16 table is a leaf");
        for r_frac in [6u32, 12, 20, 30] {
            let rs: Vec<B> = (0..32)
                .map(|i| {
                    crate::wide::fixed_point_to_field::<B>(false, (1u64 << r_frac) + 2 * i + 1, r_frac)
                })
                .collect();
            assert_eq!(
                leaf_frac(&rs),
                Some(Frac(r_frac)),
                "an rsqrt row-scale vector at r_frac={r_frac} is a leaf"
            );
        }
    }

    /// **THE EQUIVALENCE GATE FOR THE FUSED LEAF READING.**
    /// [`leaf_frac_and_mantissa_bits`] replaces TWO full passes over a weight
    /// tensor with one. That is only a win if it is the same two numbers, so the
    /// claim is checked against the functions it replaces — element for element,
    /// on every shape the forward can hand it — rather than argued in the doc.
    ///
    /// The battery deliberately includes the cases where a "max mantissa" and a
    /// "shared frac" interact badly: buffers whose widest element is NOT the one
    /// with the fewest trailing zeros (so the `>> drop` shift matters), buffers
    /// containing zeros (which `required_mantissa_bits` charges one bit for),
    /// negatives, the all-zero buffer, the empty buffer, and the singleton.
    ///
    /// MUTATION CHECK — all three EXECUTED, all three caught:
    ///  * `let widest = max_m;` (drop the `>> drop` shift, i.e. report the width
    ///    at frac 40) → fails at `singleton`, and also fails the wiring gate
    ///    `resident::mlp::sound::the_fused_down_reading_is_the_scan_it_replaces`;
    ///  * `64 - widest.leading_zeros()` (drop the `widest.max(1)` zero floor) →
    ///    fails at `all-zero`. Note this one is caught HERE ONLY — the guard-level
    ///    gate passes it, because a down-projection is never all zeros;
    ///  * `max_m = m;` (track the LAST nonzero rather than the max) → fails at
    ///    `one zero among leaves`, and at the wiring gate's `flat` shape.
    #[test]
    fn the_fused_leaf_reading_is_the_two_scans_it_replaces() {
        let f = |s: bool, m: u64, k: u32| crate::wide::fixed_point_to_field::<B>(s, m, k);
        let mut cases: Vec<(&str, Vec<B>)> = vec![
            ("empty", vec![]),
            ("all-zero", vec![B::from(0u64); 8]),
            ("singleton", vec![f(false, 3, 9)]),
            ("one zero among leaves", vec![B::from(0u64), f(false, 5, 7), f(true, 3, 7)]),
            // The widest element (m=1023 at frac 4) is NOT the finest (m=1 at
            // frac 30): the shared frac is 30, so the widest lifts to 1023<<26.
            ("widest is not finest", vec![f(false, 1023, 4), f(false, 1, 30)]),
            // …and the reverse ordering, so the loop cannot pass by tracking only
            // the last-seen element.
            ("finest first", vec![f(false, 1, 30), f(false, 1023, 4)]),
            ("negatives dominate", vec![f(true, 12345, 11), f(false, 3, 11)]),
            ("all at one frac", vec![f(false, 7, 3), f(true, 5, 3), f(false, 1, 3)]),
        ];
        // Every single-element frac in range, and a two-element buffer per frac
        // pair — the exhaustive part. Magnitudes are kept inside `LEAF_MAG_MAX`
        // (`bits(m) + LEAF_FRAC_MAX − k ≤ 52`), which is the precondition the
        // battery is not testing; the refusal direction is its own block below.
        for k in 0..=LEAF_FRAC_MAX {
            cases.push(("sweep single", vec![f(false, (1u64 << k.min(11)) | 1, k)]));
        }
        for a in (2..=LEAF_FRAC_MAX).step_by(7) {
            for b in (2..=LEAF_FRAC_MAX).step_by(5) {
                cases.push(("sweep pair", vec![f(false, 12345, a), f(true, 67, b)]));
            }
        }
        // A genuinely WIDE mantissa at a fine frac — the shape `Wdown` has.
        cases.push(("wide at a fine frac", vec![f(false, (1u64 << 30) | 1, 38), f(false, 3, 38)]));
        // The three REAL leaf shapes the forward actually reads.
        cases.push((
            "fp8 weights",
            (0..256).map(|i| Fp8::quantize((i as f64 - 128.0) / 130.0).to_field::<B>()).collect(),
        ));
        cases.push((
            "bf16 table",
            (0..256).map(|i| Bf16::quantize((i as f64 - 128.0) / 999.0).to_field::<B>()).collect(),
        ));
        cases.push((
            "rsqrt row scales",
            (0..64).map(|i| f(false, (1u64 << 20) + 2 * i + 1, 20)).collect(),
        ));

        // **THE PARALLEL ARM, WHICH EVERY CASE ABOVE MISSES.** The battery's
        // largest buffer is 256 elements and the split threshold is `PAR_MIN`
        // (4096), so before this case the `par_iter` branch was unreachable from
        // the suite — a gated path that no test drives is not gated
        // (`cuda-gated-test-is-not-a-test`). One buffer past the threshold, built
        // to contain every interaction the small cases test separately: zeros
        // (the one-bit floor), negatives, and a widest element that is NOT the
        // finest, planted far apart so a wrong split cannot keep them together.
        let big: Vec<B> = (0..(crate::stark::requant_ext::PAR_MIN + 37))
            .map(|i| match i {
                0 => f(false, 1023, 4),          // the WIDEST, at a coarse frac
                7 => B::from(0u64),              // a zero near the front
                n if n + 1 == crate::stark::requant_ext::PAR_MIN + 37 => f(false, 1, 30), // the FINEST, last
                n if n % 5 == 0 => B::from(0u64),
                n if n % 3 == 0 => f(true, (n as u64 % 97) + 1, 11),
                n => f(false, (n as u64 % 89) + 1, 11),
            })
            .collect();
        assert!(
            big.len() >= crate::stark::requant_ext::PAR_MIN,
            "this case exists to cross the parallel threshold; it must"
        );
        cases.push(("past PAR_MIN — the parallel arm", big));

        // **THE CLAMP'S INPUT CLASS — AND THIS CASE DOES NOT GATE THE CLAMP.**
        // Every element is INTEGER-valued, so at `LEAF_FRAC_MAX = 40` each
        // mantissa is `even << 40` and carries MORE than 40 trailing zeros: this
        // is the only class of input an unclamped per-element `trailing_zeros()`
        // can reach at all, and it is past `PAR_MIN` with no finer element
        // anywhere, so no `min` can hide it.
        //
        // MUTATION, EXECUTED 2026-09-23 — **THE MUTANT SURVIVES.** Delete the
        // `.min(LEAF_FRAC_MAX)` in `leaf_drop_and_mantissa` and this case still
        // passes, and so does a sweep of even-integer buffers at 4096…16385.
        // Reason: rayon's `reduce(identity, op)` folds each chunk FROM `identity`,
        // so `LEAF_FRAC_MAX` is in every combine regardless of the split, and the
        // uncapped `drop` never survives. The clamp is correct defence against a
        // schedule rayon is PERMITTED to adopt (and against `reduce_with`, which
        // has no identity), not a live fix — see the fold comment in
        // `leaf_frac_and_mantissa_bits`. The comment that used to sit here claimed
        // this case caught it; it never did. The invariant is gated directly, per
        // element, in `the_per_element_leaf_reading_is_clamped` below, which is
        // the only level at which it is observable.
        //
        // Every `m` is EVEN, so at frac 40 the mantissa is `m << 40` with at
        // least 41 trailing zeros — STRICTLY past the clamp, which an odd `m`
        // would only reach exactly. Widest is 1024 (11 bits; `11 + 40 ≤ 52`
        // keeps the whole buffer inside `LEAF_MAG_MAX`).
        cases.push((
            "integers only, past PAR_MIN — the drop clamp",
            (0..(crate::stark::requant_ext::PAR_MIN + 5))
                .map(|i| f(i % 4 == 3, 2 * ((i as u64 % 512) + 1), 0))
                .collect(),
        ));

        let mut checked = 0usize;
        for (what, vals) in &cases {
            let fused = leaf_frac_and_mantissa_bits(vals)
                .unwrap_or_else(|| panic!("{what}: the battery is all in-range leaves"));
            let frac = leaf_frac(vals).expect("…so the reference agrees it is one");
            assert_eq!(fused.frac(), frac, "{what}: the fused frac IS leaf_frac's");
            assert_eq!(
                fused.mantissa_bits(),
                required_mantissa_bits(vals, frac),
                "{what}: the fused width IS required_mantissa_bits at that frac \
                 (frac {}, n {})",
                frac.get(),
                vals.len(),
            );
            checked += 1;
        }
        assert!(checked > 60, "the battery must be broad, got {checked} cases");

        // FAIL-CLOSED, in the same direction and on the same inputs: an
        // out-of-range leaf is refused, not answered.
        for i in 1..=32u64 {
            let x = crate::wide::fixed_point_to_field::<B>(false, 2 * i + 1, 45);
            assert!(leaf_frac(&[x]).is_none(), "control: leaf_frac refuses frac 45");
            assert!(
                leaf_frac_and_mantissa_bits(&[x]).is_none(),
                "the fused reading must refuse EXACTLY what leaf_frac refuses — a \
                 fused reading that answers where the reference refuses would hand \
                 the wall-#7 guard a width for a tensor nothing bounds"
            );
        }
    }

    /// **THE GATE THE BATTERY ABOVE CANNOT BE** — [`leaf_drop_and_mantissa`]'s
    /// `.min(LEAF_FRAC_MAX)`, asserted where it is observable.
    ///
    /// Executed 2026-09-23: deleting that clamp leaves
    /// `the_fused_leaf_reading_is_the_two_scans_it_replaces` GREEN, its
    /// purpose-built "integers only, past `PAR_MIN`" case included, and green over
    /// a sweep of even-integer buffers at 4096…16385 besides. rayon's
    /// `reduce(identity, op)` seeds every chunk's fold from `identity`, so
    /// `LEAF_FRAC_MAX` is in every combine and the uncapped `drop` can never
    /// survive to the subtraction. A claim that it could was a comment, not a gate.
    ///
    /// So the invariant is asserted one level down, on the per-element reading
    /// itself, where no schedule stands between the mutation and the assertion.
    /// The second half then executes the hazard the clamp actually defends
    /// against: `reduce_with` is `reduce` with NO identity — a schedule rayon
    /// permits and one edit away — and under it the answer must not move.
    ///
    /// MUTATION: delete the `.min(LEAF_FRAC_MAX)` and BOTH halves fail, in BOTH
    /// profiles (the first is a plain `assert!`, the second an equality on `u32`
    /// rather than the underflowing subtraction, so neither needs `debug`).
    #[test]
    fn the_per_element_leaf_reading_is_clamped() {
        // The ONLY input class an uncapped `trailing_zeros()` can reach: an
        // INTEGER-valued element is `m · 2^40` at `LEAF_FRAC_MAX`, so its raw
        // trailing-zero count is `40 + tz(m)`, strictly past the cap for even `m`.
        // `bits(m) + 40 ≤ 52` keeps the whole sweep inside `LEAF_MAG_MAX`.
        let mut widest_raw = 0u32;
        for i in 0..512u64 {
            for sign in [false, true] {
                let m = 2 * (i + 1);
                let v = crate::wide::fixed_point_to_field::<B>(sign, m, 0);
                let (drop, mant) =
                    leaf_drop_and_mantissa(v).expect("in range: bits(m) + 40 <= 52");
                assert!(
                    drop <= LEAF_FRAC_MAX,
                    "the per-element drop must be CLAMPED: m = {m} read {drop} > \
                     {LEAF_FRAC_MAX}, and `Frac(LEAF_FRAC_MAX - drop)` underflows on it"
                );
                widest_raw = widest_raw.max(mant.trailing_zeros());
            }
        }
        assert!(
            widest_raw > LEAF_FRAC_MAX,
            "control: this sweep must actually contain readings the clamp has to cut \
             ({widest_raw} raw trailing zeros against a cap of {LEAF_FRAC_MAX}); if it \
             does not, the assertion above is vacuous"
        );

        // AND THE FOLD IS IDENTITY-FREE, which is what the clamp buys. Same
        // buffer as the battery's clamp case, folded with `reduce_with` — rayon's
        // no-identity sibling, i.e. the schedule `reduce` is permitted to become.
        use rayon::prelude::*;
        let vals: Vec<B> = (0..(crate::stark::requant_ext::PAR_MIN + 5))
            .map(|i| {
                crate::wide::fixed_point_to_field::<B>(
                    i % 4 == 3,
                    2 * ((i as u64 % 512) + 1),
                    0,
                )
            })
            .collect();
        let identity_free = vals
            .par_iter()
            .map(|&v| leaf_drop_and_mantissa(v))
            .reduce_with(|a, b| match (a, b) {
                (Some((d0, m0)), Some((d1, m1))) => Some((d0.min(d1), m0.max(m1))),
                _ => None,
            })
            .expect("non-empty")
            .expect("every element is in range");
        let shipped = leaf_frac_and_mantissa_bits(&vals).expect("…so the shipped fold agrees");
        assert_eq!(
            identity_free.0,
            LEAF_FRAC_MAX - shipped.frac().get(),
            "an identity-free fold of the per-element reading must reach the same `drop` \
             the shipped `reduce` reaches — that independence IS the clamp"
        );
        assert_eq!(
            shipped.frac().get(),
            0,
            "control: an all-integer buffer has shared frac 0, so this is the case where \
             an unclamped reading would go NEGATIVE"
        );
    }

    /// GATE (review item 1b): the budget guard fires BEFORE the cast, blames the
    /// right layer, and charges the budget to the frac actually DECLARED.
    ///
    /// The last clause is the one that cost a wrong first version. Charging the
    /// mantissa at the ANALYTIC frac turns a loose bound into a fake wall — the
    /// real checkpoint reported "63 bits against 62" for a buffer that was
    /// entirely representable, because the bound sat above the truth and every
    /// such frac is a mantissa bit the buffer does not carry.
    ///
    /// MUTATION CHECK: charge `need` instead of `need - drop` (i.e. measure at
    /// `analytic`) and the LOOSE-BOUND case below panics instead of returning
    /// `Frac(9)` with a 4-bit mantissa.
    #[test]
    fn guard_budget_charges_the_declared_frac_not_the_analytic_one() {
        // In budget: guard == tighten, and it reports the tightened frac.
        let ok: Vec<B> = vec![
            crate::wide::fixed_point_to_field::<B>(false, 3, 9),
            crate::wide::fixed_point_to_field::<B>(true, 5, 7),
        ];
        assert_eq!(guard_budget("gate-ok", &ok, Frac(20)), Ok(Frac(9)));
        assert_eq!(guard_budget("gate-ok", &ok, Frac(20)), tighten(&ok, Frac(20)).map(Ok).unwrap());

        // A LOOSE BOUND, over budget at the analytic frac and fine at the true
        // one. `3·2^-9` at analytic 62 is `3·2^53` — 55 bits, plus the residual's
        // own width it would be over; tighten drops 53 fracs and the declared
        // mantissa is 2 bits. This MUST NOT panic.
        let loose: Vec<B> = vec![
            crate::wide::fixed_point_to_field::<B>(false, 3, 9),
            crate::wide::fixed_point_to_field::<B>(true, 9, 9),
        ];
        assert_eq!(required_mantissa_bits(&loose, Frac(62)), 57, "wide AT the analytic frac");
        assert_eq!(
            guard_budget("gate-loose", &loose, Frac(62)),
            Ok(Frac(9)),
            "a loose analytic bound must TIGHTEN, not panic — the declared mantissa is 4 bits"
        );
        assert_eq!(mantissa_bits_at(&loose, Frac(9)), Some(4));

        // The GENUINE wall: a 63-bit mantissa at its OWN (odd, so untightenable)
        // frac 54 — the shape §1(b) describes. No tightening can help.
        let m: u64 = ((1u64 << 62) | 0x0DEF_BEEF_CAFE_1235) | 1;
        let wide = crate::wide::fixed_point_to_field::<B>(false, m, 54);
        assert!(
            crate::wide::decompose_exact_dyadic::<B>(wide, 54, MANTISSA_BITS).is_none(),
            "control: this really is over the 62-bit budget at its true frac"
        );
        let err = std::panic::catch_unwind(|| guard_budget("gate-over", &[wide], Frac(54)))
            .expect_err("a genuinely over-budget buffer must panic at the guard");
        let msg = err
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()).unwrap_or_default());
        assert!(msg.contains("§2.2"), "the panic must name the escape hatch: {msg}");
        assert!(msg.contains("63 bits"), "and the honest width: {msg}");
        // BOTH levers, because the two faults are not reliably distinguishable
        // from the values (see `over_budget_diagnosis` — two discriminators were
        // tried and both misclassified this very fixture).
        assert!(msg.contains("REPRESENTATION WALL"), "lever (A): {msg}");
        assert!(msg.contains("WRONG UPSTREAM EXPONENT"), "lever (B): {msg}");
        assert!(
            msg.contains("Do NOT raise MANTISSA_BITS"),
            "and refuse the constant tweak: {msg}"
        );

        // A WRONG analytic exponent — a buffer that is not a dyadic here at all —
        // must FAIL CLOSED. Which of the two refusals it takes is genuinely
        // undecidable per element, and saying so is the point: an aliased element
        // is essentially uniform in the centred range, so it reads over 62 bits
        // about half the time (the same 0.5 that
        // `decode_at_refuses_a_wrong_frac_only_statistically` pins) and lands in
        // the budget panic; otherwise it reaches the fail-closed `decode_at` and
        // comes back as the WRONG-UPSTREAM error. Over a BUFFER the second path
        // is the one taken, because every element must alias-pass for the first.
        // What must never happen is a third outcome: an `Ok` frac that does not
        // decode.
        let mut refusals = 0usize;
        for k in 1..=64u64 {
            let not_dyadic = B::from(3u64) / B::from(2 * k + 1); // no dyadic form
            match std::panic::catch_unwind(|| guard_budget("gate-wrong", &[not_dyadic], Frac(12))) {
                Err(_) | Ok(Err(_)) => refusals += 1,
                // The alias. A SINGLE element that reads under 62 bits at some
                // frac is indistinguishable from a genuine dyadic — that is the
                // coin flip `decode_at_refuses_a_wrong_frac_only_statistically`
                // pins, not a defect here, and it is why nothing in this module
                // treats a magnitude cap as the barrier.
                Ok(Ok(_)) => {}
            }
        }
        assert!(
            refusals > 16,
            "a single non-dyadic element is refused only statistically (got {refusals}/64); if \
             this ever reads ~0 the fixture stopped exercising genuine non-dyadics"
        );

        // Over a BUFFER it bites — every element would have to alias-pass — and
        // however it is refused, the message must put the WRONG-EXPONENT lever in
        // front of the reader. That is the whole content of the diagnosis: the
        // width alone reads the same as a genuine over-budget dyadic, so a message
        // that named only the renormalisation would send the reader to round a
        // buffer whose exponent is simply wrong.
        let buf: Vec<B> = (1..=64u64).map(|k| B::from(3u64) / B::from(2 * k + 1)).collect();
        let e = std::panic::catch_unwind(|| guard_budget("gate-wrong-buf", &buf, Frac(12)))
            .err()
            .map(|p| {
                p.downcast_ref::<String>().cloned().unwrap_or_else(|| {
                    p.downcast_ref::<&str>().map(|s| s.to_string()).unwrap_or_default()
                })
            })
            .or_else(|| guard_budget("gate-wrong-buf", &buf, Frac(12)).err())
            .expect("a non-dyadic BUFFER must be refused");
        assert!(e.contains("WRONG UPSTREAM"), "it must name the wrong-exponent lever: {e}");

        // All-zero: frac 0, not a panic and not an error.
        assert_eq!(guard_budget("gate-zero", &[B::from(0u64); 8], Frac(30)), Ok(Frac::ZERO));
    }

    /// `required_mantissa_bits` is the uncapped twin of `mantissa_bits_at`, and
    /// the two must agree wherever the capped one can answer at all. This is what
    /// makes "how far over budget are we" a measurable quantity instead of a
    /// `None`.
    #[test]
    fn required_mantissa_bits_agrees_with_the_capped_reading_in_range() {
        let mut rng = test_rng();
        for _ in 0..64 {
            let f = (u64::rand(&mut rng) % 20) as u32;
            let vals: Vec<B> = (0..16)
                .map(|_| {
                    let m = u64::rand(&mut rng) % (1 << 30);
                    crate::wide::fixed_point_to_field::<B>(m % 3 == 0, m, f)
                })
                .collect();
            if let Some(w) = mantissa_bits_at(&vals, Frac(f)) {
                assert_eq!(required_mantissa_bits(&vals, Frac(f)), w);
            }
        }
    }

    #[test]
    fn cast_out_rejects_a_declaration_finer_than_the_format() {
        assert_eq!(cast_out::<Fp8>(Frac(9)), Some(Frac(9)));
        assert_eq!(cast_out::<Fp8>(Frac(10)), None, "fp8 cannot carry frac 10");
        assert_eq!(cast_out::<Bf16>(Frac(21)), Some(Frac(21)));
        assert_eq!(cast_out::<Bf16>(Frac(22)), None);
    }

    /// Checked frac sums: equal to the plain ones inside u32; `None` past it.
    #[test]
    fn checked_frac_sums_refuse_past_u32() {
        for (a, b) in [(0u32, 0u32), (9, 18), (u32::MAX - 7, 7), (u32::MAX, 0)] {
            assert_eq!(mul_checked(Frac(a), Frac(b)), Some(mul(Frac(a), Frac(b))), "{a} + {b}");
            assert_eq!(hadamard_checked(Frac(a), Frac(b)), Some(hadamard(Frac(a), Frac(b))), "{a} + {b}");
            assert_eq!(rowscale_checked(Frac(a), Frac(b)), Some(rowscale(Frac(a), Frac(b))), "{a} + {b}");
        }
        for (a, b) in [(u32::MAX, 1u32), (u32::MAX - 8, 9), (1 << 31, 1 << 31), (u32::MAX, u32::MAX)] {
            assert_eq!(mul_checked(Frac(a), Frac(b)), None, "{a} + {b}");
            assert_eq!(hadamard_checked(Frac(a), Frac(b)), None, "{a} + {b}");
            assert_eq!(rowscale_checked(Frac(a), Frac(b)), None, "{a} + {b}");
        }
    }
}

// ---------------------------------------------------------------------------
// The fp8 matmul's WIDE FRAC — was `zkml_proto::attention`, which re-exports it
// now. It crossed with `stark::mlp::ext`'s verifier half, which reads it.
// ---------------------------------------------------------------------------

/// FP8 products carry at most 2^-18 scale (two min-exponent factors),
/// so exact matmul outputs over FP8 inputs are dyadics at 18 frac bits.
pub const FP8_PRODUCT_FRAC_BITS: u32 = 18;

/// The wide frac of an fp8 matmul: `FP8_PRODUCT_FRAC_BITS + s_a + s_w`.
///
/// THE ONE DEFINITION. This one-line helper existed FIVE times — `gkr`,
/// `stark::mlp::base`, `stark::mlp::ext`, `stark::mlp::backward_ext` and (as a method)
/// `mixed::wide_frac_bits` — and four of the five asserted `f >= 0` while
/// `stark::mlp::backward_ext`'s cast a possibly-negative `i32` to `u32` with NO
/// check, wrapping a negative sum to ~2^32. Same question, two answers, in twins
/// of the same argument.
///
/// The checked form is the right one, and the reason is downstream of this
/// function: the frac flows into `cast::verify_chained_ext` and thence to
/// `wide::pow2`, which asserts `|e| < 1024`. A wrapped `~2^32` exponent is not a
/// silently-wrong number, it is a VERIFIER PANIC reachable from proof metadata —
/// which is exactly what `resident::reduce`'s `FRAC_DOMAIN_MAX` guard was added to
/// fail closed on. A panic is not a rejection.
///
/// It panics rather than returning `Option` because every caller derives `s_a` /
/// `s_w` from its own witness or from already-validated public scale metadata: a
/// negative sum here is a PROVER bug, not a malformed proof. The verifier-side
/// domain guard is `resident::reduce::FRAC_DOMAIN_MAX`, which is where a hostile
/// exponent is refused.
pub fn fp8_wide_frac(s_a: i32, s_w: i32) -> u32 {
    let f = FP8_PRODUCT_FRAC_BITS as i32 + s_a + s_w;
    assert!(f >= 0, "wide frac bits went negative: {f} (s_a {s_a}, s_w {s_w})");
    f as u32
}
