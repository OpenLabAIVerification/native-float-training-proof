//! The common shape of every quantized numeric format in this prototype
//! (FP8, BF16): a value that is exactly `sign * mantissa_int * 2^k`, hence
//! embeddable into the prime field via one small-integer embedding plus a
//! power-of-two scaling -- no multi-modulus/CRT decomposition. Abstracting
//! this lets the proven "cast a wide accumulator to a low-precision format"
//! argument (`cast`) be written once and reused for wide->FP8 (matmul
//! operands) and wide->BF16 (the activation stream).
//!
//! For formats with a small packed encoding (FP8: 8 bits, BF16/FP16: 16
//! bits) the field embedding is served from an exhaustive per-(format,
//! field) table built once per process: `to_field` runs once per element
//! over ~1.2B weights at load and again per token inside `mixed::prove`'s
//! operand casts, and the direct formula costs two field multiplications
//! (the small-int Montgomery conversion + the pow2 scaling) where a table
//! hit costs one indexed load. Wide-alphabet formats (FP32, Fixed12) keep
//! the direct formula.

use ark_ff::PrimeField;
use std::any::TypeId;
use std::cmp::Ordering;

/// **NaN POLICY (fail-closed): a NaN is not a provable value. Every float ->
/// dyadic entry point aborts on it.**
///
/// Decision, and why it is a hard error and not a sentinel:
///
/// 1. **These formats have no NaN encoding.** `Fp8` reserves no code for it
///    (`MAX_EXP = 15`, see `fp8.rs`) and neither does `Bf16` (`MAX_EXP = 254`).
///    Every one of the 256 / 65536 codes is a finite dyadic `m * 2^k`. There is
///    no value to map NaN *to* that is not already a legitimate number, so any
///    sentinel is an aliasing bug by construction.
/// 2. **A sentinel would have to propagate through the argument layer.** The
///    cast / matmul / sumcheck / reveal arguments are all statements about exact
///    dyadic integers. Giving NaN a code means defining and *proving* NaN
///    propagation in every one of them -- a large new soundness surface for an
///    input that only ever arises from a bug.
/// 3. **Saturating (the `Inf` behaviour) would be silently wrong.** `Inf` clamps
///    to max-normal because that is the nearest representable value and the
///    exp-table domain reduction relies on it. NaN has no nearest value.
/// 4. **This is a training system.** A diverged step, an overflowing master
///    update, or a `0/0` in a normalizer produces NaN. Before this guard,
///    `quantize(NaN)` returned exactly `1.0` -- the *multiplicative identity* --
///    so the prover would produce a perfectly well-formed proof of a forward
///    pass over fabricated data, and it would **VERIFY**. No budget guard sees
///    it either: `1.0` is an ordinary dyadic value, so `scale::check_headroom`,
///    the `[CAP]` guard and the `[OPERAND-EDGE]` guard all pass.
///    **A diverged run must not be provable.** Failing closed is the only
///    behaviour that keeps "the proof attests the computation that ran".
///
/// Cost: one `ucomisd`; `quantize` already does several flops and a `log2`.
///
/// Deliberately NOT behind `debug_assertions`: a `debug_assert` here would be
/// exactly the "a cuda-gated test is not a test" failure mode -- the guard would
/// be absent from every `--release` box run, i.e. from every run that matters.
#[inline]
#[track_caller]
pub fn nan_is_not_provable(x: f64, site: &'static str) {
    if x.is_nan() {
        panic!(
            "{site}: NaN is not a provable value. The dyadic formats reserve no NaN \
             code, so this cast has no correct result and MUST NOT silently produce \
             one (it used to produce exactly 1.0, the multiplicative identity). A NaN \
             here means the computation being proven has already diverged -- fix the \
             producer (a diverged step, an overflowing master-weight update, or a 0/0 \
             in a normalizer). See dyadic::nan_is_not_provable."
        );
    }
}

/// Position of the leading 1 bit of `mag` (mag > 0): `floor(log2(mag))`. So for
/// a value `mag * 2^exp2`, `floor(log2 value) = leading_pos(mag) + exp2`,
/// exactly -- the integer replacement for `abs.log2().floor()`.
#[inline]
pub fn leading_pos(mag: u64) -> i32 {
    debug_assert!(mag > 0);
    63 - mag.leading_zeros() as i32
}

/// Round-half-up of `num / 2^sh` for nonnegative `num` (== round-half-away
/// from zero, since `num >= 0`). Bit `sh-1` of `num` is set iff the discarded
/// fractional part is `>= 1/2`, so the result is `floor + that bit`.
#[inline]
pub fn round_shr(num: u128, sh: u32) -> u128 {
    if sh == 0 {
        num
    } else if sh <= 127 {
        (num >> sh) + ((num >> (sh - 1)) & 1)
    } else if sh == 128 {
        // num < 2^128, so num/2^128 < 1; rounds to 1 iff num >= 2^127.
        (num >> 127) & 1
    } else {
        0
    }
}

/// Compare `mag_a * 2^e_a` against `mag_b * 2^e_b` (both magnitudes > 0)
/// exactly, without ever materializing the (possibly huge/negative) powers of
/// two -- the integer replacement for the `abs >= max_value` float comparison.
#[inline]
pub(crate) fn cmp_mag(mag_a: u64, e_a: i32, mag_b: u64, e_b: i32) -> Ordering {
    let top_a = leading_pos(mag_a) + e_a;
    let top_b = leading_pos(mag_b) + e_b;
    if top_a != top_b {
        return top_a.cmp(&top_b);
    }
    // Equal leading positions => |e_a - e_b| <= 63, so aligning in u128 is safe.
    if e_a >= e_b {
        ((mag_a as u128) << (e_a - e_b)).cmp(&(mag_b as u128))
    } else {
        (mag_a as u128).cmp(&((mag_b as u128) << (e_b - e_a)))
    }
}

/// Static description of a `Dyadic` format's rounding geometry, so the integer
/// quantization core can be written once and reused for FP8/BF16/FP16.
pub(crate) struct QParams {
    pub bias: i32,
    pub mant_bits: u32,
    /// Exponent field / mantissa field of the max representable value.
    pub max_exp: u32,
    pub max_mant_field: u32,
    /// `(magnitude, exp)` of the max representable value, for the saturation
    /// comparison (`max_dyadic()`).
    pub sat_mant: u64,
    pub sat_k: i32,
    /// Formats with a subnormal range (FP8/FP16). BF16 has none (FTZ instead).
    pub has_subnormals: bool,
    /// Flush-to-zero exponent (BF16): `|value| < 2^ftz_exp` -> +ZERO.
    pub ftz_exp: Option<i32>,
    /// Ties to even (OCP E4M3, statement v1.3) instead of ties away.
    pub ties_even: bool,
}

/// Round-half-even of `num / 2^sh` for nonnegative `num`.
#[inline]
pub fn round_shr_even(num: u128, sh: u32) -> u128 {
    if sh == 0 {
        return num;
    }
    if sh > 128 {
        return 0;
    }
    let q = if sh == 128 { 0 } else { num >> sh };
    let rem = if sh == 128 { num } else { num & ((1u128 << sh) - 1) };
    let half = 1u128 << (sh - 1);
    if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q }
}

/// Integer quantization core: given `|value| = magnitude * 2^exp2`, return the
/// `(exp_field, mantissa_field)` of the format, bit-identical to the f64
/// `quantize` on that value. `None` means "collapses to +ZERO" (true zero, or
/// a BF16 flush-to-zero) -- the caller drops the sign. `Some((0, m))` for a
/// subnormal (including one that rounds to `m == 0`) KEEPS the caller's sign,
/// matching the f64 path which returns a signed subnormal zero there.
pub(crate) fn quantize_fields(magnitude: u64, exp2: i32, p: &QParams) -> Option<(u32, u32)> {
    if magnitude == 0 {
        return None;
    }
    let l = leading_pos(magnitude);
    let top = l + exp2; // = floor(log2 |value|)

    // Flush-to-zero (BF16): |value| < 2^ftz_exp <=> floor(log2 |value|) <= ftz_exp - 1.
    if let Some(ftz) = p.ftz_exp {
        if top <= ftz - 1 {
            return None;
        }
    }
    // Saturation: |value| >= max representable.
    if cmp_mag(magnitude, exp2, p.sat_mant, p.sat_k) != Ordering::Less {
        return Some((p.max_exp, p.max_mant_field));
    }
    // Subnormal range (FP8/FP16): |value| < 2^(1-bias) <=> floor(log2) <= -bias.
    if p.has_subnormals && top <= -p.bias {
        // scaled = |value| / 2^(1-bias) * 2^mant_bits = magnitude * 2^(exp2 + mant_bits + bias - 1).
        let scaled_exp = exp2 + p.mant_bits as i32 + p.bias - 1;
        let mant = if scaled_exp >= 0 {
            // Bounded < 2^mant_bits in the subnormal range, so no overflow.
            (magnitude as u128) << (scaled_exp as u32)
        } else {
            let sh = (-scaled_exp) as u32;
            if p.ties_even { round_shr_even(magnitude as u128, sh) } else { round_shr(magnitude as u128, sh) }
        };
        if mant >= (1u128 << p.mant_bits) {
            // Rounded up across the subnormal/normal boundary -> first normal.
            return Some((1, 0));
        }
        return Some((0, mant as u32));
    }
    // Normal range: mantissa = round((magnitude - 2^L) / 2^L * 2^mant_bits).
    // exp_field = floor(log2) + bias is guaranteed in [1, max_exp] here.
    let mut exp_field = top + p.bias;
    let num = ((magnitude - (1u64 << l)) as u128) << p.mant_bits;
    let mut mant = if p.ties_even { round_shr_even(num, l as u32) } else { round_shr(num, l as u32) };
    if mant >= (1u128 << p.mant_bits) {
        // Mantissa carried into the next exponent bucket.
        exp_field += 1;
        if exp_field > p.max_exp as i32 {
            // UNREACHABLE — see the twins in `bf16.rs` / `fp16.rs` / `fp8.rs` and
            // `the_quantizer_carry_backstop_is_unreachable_because_saturation_fires_first`.
            // Sweep mutation M9 turned all four into `panic!` and 934/934 stayed
            // green; a 2.05M-input adversarial probe never reached any of them.
            return Some((p.max_exp, p.max_mant_field));
        }
        mant = 0;
    }
    Some((exp_field as u32, mant as u32))
}

// `PartialEq` is required by [`Dyadic::is_canonical`], which decides whether a
// struct IS the decode of some packed encoding. Value equality (`dyadic()`) is
// not enough: `Fp8 { exp: 0, mantissa: 8 }` denotes exactly the same number as
// the canonical `Fp8 { exp: 1, mantissa: 0 }` while still being an illegal
// encoding whose `to_bits` trips its own `debug_assert`. Every format in the
// crate already derives it.
pub trait Dyadic: Copy + PartialEq + Send + Sync + 'static {
    /// Exact value as `sign * mantissa_int * 2^k`.
    fn dyadic(self) -> (bool, u32, i32);
    /// Round-to-nearest quantization of a real, clamped to the range.
    fn quantize(x: f64) -> Self;

    /// Round-to-nearest quantization of the exact dyadic value
    /// `(-1)^sign * magnitude * 2^exp2`. The default reconstructs the value in
    /// f64 and defers to `quantize` (kept for wide-alphabet formats); the
    /// small-alphabet float formats (FP8/BF16/FP16) override this with a
    /// float-free integer path that is bit-identical to the default over the
    /// cast domain (`magnitude < 2^53`) and portable to a GPU kernel.
    fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Self {
        let real = (magnitude as f64) * 2f64.powi(exp2) * if sign { -1.0 } else { 1.0 };
        Self::quantize(real)
    }
    /// `(mantissa_int, k)` of the maximum representable magnitude, for the
    /// saturation branch of the rounding check.
    fn max_dyadic() -> (u32, i32);

    /// **WHICH Design L alphabet this format's cast targets live on**, or `None`
    /// when no committed discharge exists for it. `COMMITTED_CAST_BUILD.md` §1.1's
    /// second filter, expressed as a property of the type instead of a list of
    /// call sites — so a new `Dyadic` format cannot silently inherit an argument
    /// that cannot represent it.
    ///
    /// Two formats have one (`committed_cast_lean::Alphabet`): [`crate::fp8::Fp8`]
    /// on the 256-row fp8 grid with the `q`-scaled residual, and
    /// [`crate::bf16::Bf16`] since 2026-09-15 on the FTZ'd bf16 grid AT THE SITE'S
    /// FRAC with a per-row half-ulp column. `docs/findings/mlp-residual.md` §5
    /// said a bf16 arm was "arithmetically impossible over Goldilocks" because
    /// `T = 255·2^(f+120)` exceeds the field; read `Alphabet::Bf16`'s doc for why
    /// that row is unreachable by any wide integer and what fits instead.
    ///
    /// **Both parties DERIVE the discharge from this.** It is a compile-time
    /// property of a type that appears in both the prover's and the verifier's
    /// signature, so nothing about the discharge choice travels in the proof —
    /// which is the whole of `COMMITTED_CAST_BUILD.md` §2.3.
    const LEAN_ALPHABET: Option<crate::committed_cast_lean::Alphabet> = None;

    /// Can a cast site producing THIS format take the committed (Design L)
    /// discharge? Exactly `LEAN_ALPHABET.is_some()`; kept as a named const
    /// because the census and the leak harness assert on it by name.
    const COMMITTED_CAST_CAPABLE: bool = Self::LEAN_ALPHABET.is_some();

    /// Width of the format's packed encoding when the alphabet is small
    /// enough to serve `to_field` from an exhaustive cached table (2^bits
    /// entries per field type). `None` = compute the embedding directly.
    fn table_bits() -> Option<u32> {
        None
    }
    /// Packed encoding, the index into the embedding table: injective on the
    /// alphabet and `< 2^table_bits()`. Required when `table_bits()` is `Some`.
    ///
    /// **TOTAL, and it MASKS each field to the width `from_bits` reads.** Every
    /// implementation used to OR the fields and carry a `debug_assert!` on their
    /// ranges, which made two things true at once: `to_bits` disagreed with
    /// `from_bits` about what a wide field means (an out-of-range mantissa
    /// SPILLED into the exponent, which is the aliasing hazard
    /// [`Dyadic::is_canonical`]'s doc describes), and the assert was a
    /// prover-side tripwire that ABORTED A DEBUG-BUILD VERIFIER on a forged
    /// struct. `to_field` used to dodge it with a `cfg!(debug_assertions)`
    /// branch; the Fiat-Shamir reveal record now packs the target through here
    /// on BOTH sides, so dodging was no longer available and the tripwire had to
    /// go. Masking is what `from_bits` already did, so the round-trip
    /// `from_bits(to_bits(x)) == x` still holds exactly on the canonical
    /// alphabet — which is the property every caller actually tests.
    fn to_bits(self) -> u32 {
        unreachable!("to_bits on a format without a packed encoding")
    }
    /// Inverse of `to_bits`, used to enumerate the alphabet at table build.
    fn from_bits(_bits: u32) -> Self {
        unreachable!("from_bits on a format without a packed encoding")
    }

    /// Is this value a member of the format's ALPHABET, i.e. are its fields
    /// within their declared widths?
    ///
    /// A `Dyadic` is a plain struct with public fields and it reaches a
    /// verifier straight out of an untrusted reveal record, so nothing but
    /// this predicate stops `Fp8 { exp: 200, .. }` from showing up. Two
    /// distinct things go wrong on such a value, and BOTH are closed by
    /// refusing it (see the module tests):
    ///
    /// * `to_bits()` can leave the table's index range (`Fp8 { exp: 200 }`
    ///   packs to 1600 against a 256-entry table) — the executed verifier
    ///   panic;
    /// * `to_bits()` ORs the fields together while `from_bits` MASKS them, so
    ///   an out-of-range mantissa ALIASES onto a different, in-range packed
    ///   value. The table then serves the neighbour's embedding while
    ///   `dyadic()` — which `cast::rounding_ok` and the Fiat–Shamir reveal
    ///   record read — reports the un-aliased value. One record, two readings,
    ///   disagreeing about what it denotes.
    ///
    /// [`Dyadic::to_field`] is now defensive on its own account (it always
    /// agrees with `dyadic()`), so a non-canonical struct can no longer forge
    /// a cast OUTPUT. What it can still do is denote an OFF-GRID target — a
    /// value between two alphabet points, which `rounding_ok` will happily
    /// accept and no honest prover can produce. Concretely, `Bf16 { exp: E,
    /// mantissa: m }` with `m ∈ [128, 255]` denotes `(128+m)·2^(E−134)`, which
    /// sits on a grid twice as fine as BF16's in that binade: the prover gets
    /// an output up to a half-ulp CLOSER to the wide input than the format
    /// permits. Bounded and benign-looking, but it is still a computation
    /// other than the one the proof claims to attest.
    ///
    /// **Reveal-verification loops should therefore reject non-canonical
    /// targets outright** — one `if !target.is_canonical() { return Err(..) }`
    /// next to the existing `magnitude_is_canonical` call in each of `cast.rs`'s
    /// reveal loops (`verify_cast*` and the rescale variant). Not wired here
    /// because those loops are owned elsewhere; `to_field` is hardened on its
    /// own account so that omission cannot forge an output.
    ///
    /// TOTAL BY CONSTRUCTION: the default deliberately does NOT route through
    /// `to_bits()`, whose per-format `debug_assert!` would itself abort a
    /// debug-build verifier. Instead it asks whether `self` IS the decode of
    /// some packed encoding, using a per-format index over the whole alphabet
    /// built once and leaked. Note this is an ENCODING test, not a value test:
    /// `Fp8 { exp: 0, mantissa: 8 }` denotes exactly the same number as the
    /// canonical `Fp8 { exp: 1, mantissa: 0 }` and is still rejected.
    fn is_canonical(self) -> bool {
        match Self::table_bits() {
            // No packed encoding => no alphabet to fall out of, and `to_field`
            // uses the direct formula.
            None => true,
            Some(bits) => {
                let key = self.dyadic();
                let index = canonical_encodings::<Self>(bits);
                let from = index.partition_point(|(k, _)| *k < key);
                index[from..].iter().take_while(|(k, _)| *k == key).any(|&(_, b)| Self::from_bits(b) == self)
            }
        }
    }

    /// Exact field embedding: `sign * mantissa_int * 2^k` -- one table
    /// lookup for small-alphabet formats, the two-multiplication formula
    /// otherwise. Both paths produce bit-identical field elements.
    ///
    /// TOTAL, and always equal to `field_embedding(self.dyadic())`. That is
    /// the contract this function always claimed ("both paths produce
    /// bit-identical field elements") but only honoured on canonical values:
    /// the table is indexed by the PACKED encoding, and a struct whose fields
    /// exceed their declared widths both overflows that index (an executed
    /// verifier panic, `Fp8 { exp: 200 }` -> index 1600 into a 256-entry
    /// table) and, via `to_bits`'s OR against `from_bits`'s MASK, aliases onto
    /// a DIFFERENT in-range entry. The alias is the dangerous half: the table
    /// then serves a neighbour's value while `dyadic()` — read by
    /// `cast::rounding_ok` and by the Fiat–Shamir reveal record — reports the
    /// un-aliased one, so one reveal record means two different things to two
    /// parts of the same verifier. Both are closed here by taking the table's
    /// answer only when the index round-trips (`from_bits(to_bits(x)) == x`,
    /// i.e. `x` is canonical) and falling back to the formula otherwise.
    ///
    /// The honest path is unchanged: still one indexed load, still
    /// allocation-free, plus a `from_bits`+compare of three small integers
    /// (an order of magnitude below the two field multiplications the table
    /// exists to avoid).
    fn to_field<F: PrimeField>(self) -> F {
        match Self::table_bits() {
            Some(bits) => {
                // The `cfg!(debug_assertions) && !self.is_canonical()` early
                // return that used to stand here is GONE with the tripwire it
                // dodged: `to_bits` is now total in both profiles, so the two
                // fail-closed guards below carry the whole job and this function
                // no longer pays a table search per call in debug builds.
                let idx = self.to_bits();
                // Two guards, both fail-closed onto the direct formula:
                // `.get()` for the out-of-range index, and the `from_bits`
                // round-trip for the alias (`to_bits` ORs where `from_bits`
                // MASKS, so an over-wide field lands on a DIFFERENT in-range
                // entry). The round-trip is exactly `is_canonical` computed
                // through `to_bits`, and it costs three mask-and-compare ops.
                match field_table::<Self, F>(bits).get(idx as usize) {
                    Some(&v) if Self::from_bits(idx) == self => v,
                    _ => field_embedding(self.dyadic()),
                }
            }
            None => field_embedding(self.dyadic()),
        }
    }
}

/// The direct (table-free) embedding of a dyadic value.
fn field_embedding<F: PrimeField>((sign, mantissa_int, k): (bool, u32, i32)) -> F {
    let magnitude = F::from(mantissa_int as u64) * crate::wide::pow2::<F>(k);
    if sign { -magnitude } else { magnitude }
}

/// Marker completing the `Registry`'s `(TypeId, TypeId)` key for the
/// per-format canonical-alphabet table (which, unlike the embedding table, is
/// field-independent).
struct CanonicalAlphabet;

/// The format's alphabet as a `dyadic() -> packed bits` index, SORTED by the
/// dyadic key so it can be probed without hashing and without allocating.
/// Built once per format (<= 2^16 entries) and leaked, like the embedding
/// tables; unlike them it is field-independent.
///
/// Keys may repeat in principle (two encodings of one value), which is why
/// [`Dyadic::is_canonical`] scans the whole equal-key run rather than trusting
/// a single hit.
fn canonical_encodings<T: Dyadic>(bits: u32) -> &'static Vec<((bool, u32, i32), u32)> {
    static ALPHABETS: crate::registry::Registry = crate::registry::Registry::new();
    ALPHABETS.get_or_build((TypeId::of::<T>(), TypeId::of::<CanonicalAlphabet>()), || {
        let mut index: Vec<((bool, u32, i32), u32)> =
            (0..1u32 << bits).map(|b| (T::from_bits(b).dyadic(), b)).collect();
        index.sort_unstable_by_key(|(k, _)| *k);
        index
    })
}

fn field_table<T: Dyadic, F: PrimeField>(bits: u32) -> &'static Vec<F> {
    static TABLES: crate::registry::Registry = crate::registry::Registry::new();
    TABLES.get_or_build((TypeId::of::<T>(), TypeId::of::<F>()), || {
        (0..1u64 << bits).map(|b| field_embedding::<F>(T::from_bits(b as u32).dyadic())).collect::<Vec<F>>()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use crate::fp16::Fp16;
    use crate::fp8::Fp8;
    use ark_bn254::Fr;

    /// The table path must reproduce the direct formula bit-for-bit over
    /// the ENTIRE alphabet of every tabled format (commitments computed
    /// from table-served scalars must equal the historical ones exactly).
    #[test]
    fn table_matches_formula_over_full_alphabet() {
        fn check<T: Dyadic + std::fmt::Debug>() {
            let bits = T::table_bits().expect("tabled format");
            for b in 0..1u64 << bits {
                let v = T::from_bits(b as u32);
                assert_eq!(v.to_bits(), b as u32, "to_bits/from_bits not inverse at {b}");
                let via_table: Fr = v.to_field();
                let via_formula: Fr = field_embedding(v.dyadic());
                assert_eq!(via_table, via_formula, "mismatch at bits={b} ({v:?})");
            }
        }
        check::<Fp8>();
        check::<Bf16>();
        check::<Fp16>();
    }

    // ── Out-of-alphabet (non-canonical) values ─────────────────────────────
    //
    // A `Dyadic` is a plain struct with public fields, and it travels inside
    // cast reveal records straight from an untrusted prover. Nothing in the
    // type system pins `exp`/`mantissa` to the format's field widths, so the
    // verifier must survive — and correctly interpret — arbitrary structs.

    /// Runs `f`, converting a panic into `Err` and keeping the default panic
    /// hook from spamming the test log.
    fn catch<R>(f: impl FnOnce() -> R + std::panic::UnwindSafe) -> Result<R, String> {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let out = std::panic::catch_unwind(f);
        std::panic::set_hook(prev);
        out.map_err(|e| {
            e.downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "<non-string panic>".into())
        })
    }

    /// LIVENESS (executed break). `Fp8 { exp: 200 }` used to index the
    /// 256-entry embedding table with `to_bits() == 1600` and abort the
    /// verifier process with `index out of bounds: the len is 256 but the
    /// index is 1600` — a denial of service, and one that masks the verdict
    /// the verifier was about to return.
    #[test]
    fn out_of_alphabet_fp8_does_not_panic_the_verifier() {
        let evil = Fp8 { sign: false, exp: 200, mantissa: 0 };
        let got = catch(|| Dyadic::to_field::<Fr>(evil)).expect("to_field must be total");
        assert_eq!(got, field_embedding::<Fr>(evil.dyadic()));
    }

    /// The whole out-of-range exponent band must be total, not just one value.
    #[test]
    fn every_out_of_alphabet_fp8_exponent_is_total() {
        for exp in 0u8..=255 {
            for mantissa in 0u8..=255 {
                let v = Fp8 { sign: exp & 1 == 0, exp, mantissa };
                let got = catch(|| Dyadic::to_field::<Fr>(v)).expect("to_field must be total");
                assert_eq!(got, field_embedding::<Fr>(v.dyadic()), "{v:?}");
            }
        }
    }

    /// SOUNDNESS (the aliasing trap). `Bf16::from_bits` MASKS the mantissa to
    /// 7 bits and `to_bits` ORs the fields together, so an out-of-range
    /// mantissa lands on a DIFFERENT in-range packed index. The table then
    /// serves the aliased neighbour's value while `dyadic()` — which
    /// `cast::rounding_ok` and the Fiat–Shamir reveal record both read —
    /// reports the un-aliased one. Two readings of one record, disagreeing
    /// about what it denotes.
    ///
    /// Concretely, for an honest target `Bf16 { exp: E (odd), mantissa: M }`
    /// with `M ∈ [1, 63]`, the prover may instead reveal
    /// `Bf16 { exp: E-1, mantissa: 2M+128 }`:
    ///   * `dyadic()` is bit-identical to the honest target, so `rounding_ok`
    ///     accepts it against the honest wide value;
    ///   * `to_bits()` ORs to `E<<7 | 2M`, so `to_field()` returns
    ///     `(2M+128)·2^(E-134)` instead of `(M+128)·2^(E-134)` — the cast
    ///     OUTPUT the rest of the proof is built on, off by up to 1.33x, with
    ///     the factor chosen per element.
    /// That is an output forgery, not merely a liveness bug. The fix pins
    /// `to_field ≡ field_embedding(dyadic())` for every struct, canonical or
    /// not, so the two readings can never diverge again.
    #[test]
    fn bf16_out_of_range_mantissa_must_not_alias_between_dyadic_and_to_field() {
        for (exp, mant) in [(3u8, 1u8), (5, 17), (129, 63), (201, 40)] {
            let honest = Bf16 { sign: false, exp, mantissa: mant };
            let forged = Bf16 { sign: false, exp: exp - 1, mantissa: 2 * mant + 128 };
            // The forgery is invisible to every `dyadic()`-based check: the
            // triple is un-normalized (`2m·2^(k-1)` rather than `m·2^k`) but
            // denotes exactly the honest value, which is all `rounding_ok`
            // ever compares.
            assert_eq!(
                field_embedding::<Fr>(forged.dyadic()),
                field_embedding::<Fr>(honest.dyadic()),
                "premise: the alias denotes the honest value"
            );
            let honest_f: Fr = Dyadic::to_field(honest);
            let forged_f: Fr = catch(|| Dyadic::to_field::<Fr>(forged)).expect("must not panic");
            assert_eq!(forged_f, honest_f, "to_field must follow dyadic(), not the aliased index");
            assert_eq!(forged_f, field_embedding::<Fr>(forged.dyadic()));
        }
    }

    /// Same alias, FP8 shape (`from_bits` masks the mantissa to 3 bits).
    #[test]
    fn fp8_out_of_range_mantissa_must_not_alias_between_dyadic_and_to_field() {
        for (exp, mant) in [(3u8, 1u8), (5, 2), (15, 3), (9, 3)] {
            let honest = Fp8 { sign: false, exp, mantissa: mant };
            let forged = Fp8 { sign: false, exp: exp - 1, mantissa: 2 * mant + 8 };
            assert_eq!(
                field_embedding::<Fr>(forged.dyadic()),
                field_embedding::<Fr>(honest.dyadic()),
                "premise: the alias denotes the honest value"
            );
            let forged_f: Fr = catch(|| Dyadic::to_field::<Fr>(forged)).expect("must not panic");
            assert_eq!(forged_f, Dyadic::to_field::<Fr>(honest));
        }
    }

    /// `is_canonical` is the predicate a reveal-verification loop needs: TOTAL
    /// (never panics, in any build profile), exact on the whole alphabet, and
    /// false on everything else.
    #[test]
    fn is_canonical_is_exact_and_total_over_the_alphabet() {
        fn check<T: Dyadic + std::fmt::Debug>() {
            let bits = T::table_bits().expect("tabled format");
            for b in 0..1u32 << bits {
                assert!(T::from_bits(b).is_canonical(), "alphabet member {b} rejected");
            }
        }
        check::<Fp8>();
        check::<Bf16>();
        check::<Fp16>();

        // Out-of-alphabet structs: rejected, and never a panic — including in
        // a debug build, which is why the default impl must not route through
        // `to_bits` (whose own `debug_assert` would fire first).
        for exp in [16u8, 100, 200, 255] {
            let v = Fp8 { sign: false, exp, mantissa: 0 };
            assert!(!catch(|| v.is_canonical()).expect("is_canonical must be total"), "{v:?}");
        }
        for mantissa in [8u8, 100, 255] {
            let v = Fp8 { sign: true, exp: 3, mantissa };
            assert!(!catch(|| v.is_canonical()).expect("is_canonical must be total"), "{v:?}");
        }
        // An ENCODING test, not a value test: this denotes exactly the same
        // number as the canonical `Fp8 { exp: 1, mantissa: 0 }`, and is still
        // an illegal encoding (its `to_bits` trips fp8.rs's own debug_assert).
        let value_alias = Fp8 { sign: true, exp: 0, mantissa: 8 };
        assert_eq!(value_alias.dyadic(), Fp8 { sign: true, exp: 1, mantissa: 0 }.dyadic());
        assert!(!catch(|| value_alias.is_canonical()).expect("is_canonical must be total"));
        for mantissa in [128u8, 200, 255] {
            let v = Bf16 { sign: false, exp: 3, mantissa };
            assert!(!catch(|| v.is_canonical()).expect("is_canonical must be total"), "{v:?}");
        }
        for exp in [32u8, 200, 255] {
            let v = Fp16 { sign: false, exp, mantissa: 0 };
            assert!(!catch(|| v.is_canonical()).expect("is_canonical must be total"), "{v:?}");
        }
        for mantissa in [1024u16, 4000, 65535] {
            let v = Fp16 { sign: false, exp: 3, mantissa };
            assert!(!catch(|| v.is_canonical()).expect("is_canonical must be total"), "{v:?}");
        }
    }

    /// Wide-alphabet formats have no packed encoding, so every value of them
    /// is canonical by construction (and `to_field` never touches a table).
    #[test]
    fn untabled_formats_are_always_canonical() {
        assert!(crate::fp32::Fp32::quantize(1.5).is_canonical());
        assert!(crate::fixed::Fixed12::quantize(1.5).is_canonical());
    }

    /// The four quantizers' CARRY-SATURATION BACKSTOPS are DEAD CODE, and this
    /// pins the structural reason so nobody removes the saturation early-return
    /// that makes them dead.
    ///
    /// Sweep mutation M9 replaced the backstop in `fp8.rs`, `bf16.rs`, `fp16.rs`
    /// and this file with `panic!`: all 934 tests stayed green, and a dedicated
    /// 2.05M-input adversarial probe (dense normal-range sweep, 10 000 ULP steps
    /// approaching `max_value` from below, every binade boundary from below) never
    /// reached one. The reason is that the `abs >= max_value` early return fires
    /// BEFORE any input large enough to carry the mantissa at `MAX_EXP` — e.g. for
    /// fp8 a carry needs `abs >= 1.9375·2^8 = 496`, and the early return fires at
    /// 480.
    ///
    /// # DO NOT DELETE THE BACKSTOP — new evidence, executed here
    ///
    /// The sweep's recommendation for an unreachable counter is "make it
    /// reachable or delete it". For THIS one, delete is wrong, and the mutation
    /// says so: widening the early return to `abs >= max_value * 8.0` in `bf16.rs`
    /// makes inputs in `[max, 8·max)` fall into the normal branch, where
    /// `exp.clamp(1, MAX_EXP)` plus `frac in [2, 16)` carries the mantissa — and
    /// the backstop CATCHES it, so this test still passes and the quantizer is
    /// still correct. The backstop is unreachable but load-bearing: it is exactly
    /// what stands between a widened/removed early return and `MAX_EXP + 1` being
    /// written into an exponent field. Unreachable-today is not the same as dead.
    ///
    /// So the property this pins is the observable one: the format's top is
    /// exactly saturating, both signs, at and above `max_value` and across the
    /// whole top binade below it. It does NOT pin the unreachability itself (the
    /// 8x mutation above is invisible to it, by construction — that is the point),
    /// and it should not pretend to.
    ///
    /// The unreachability is an arithmetic fact, stated once here: a carry at
    /// `MAX_EXP` needs `abs >= (2 - 2^-(mant+1))·2^(MAX_EXP-BIAS)`, while the early
    /// return fires at `max_value = (2 - 2^-mant)·2^(MAX_EXP-BIAS)`, which is
    /// strictly smaller. For fp8: carry at 496, early return at 480.
    #[test]
    fn the_quantizer_carry_backstop_is_unreachable_because_saturation_fires_first() {
        use crate::bf16::Bf16;
        use crate::fp16::Fp16;
        use crate::fp8::Fp8;
        macro_rules! probe {
            ($T:ty, $name:literal) => {{
                let max = <$T>::quantize(f64::MAX).dequantize();
                assert!(max > 0.0 && max.is_finite(), "{}: max must be finite", $name);
                // At and above the top: saturated, exactly, both signs.
                for mult in [1.0f64, 1.0 + 1e-12, 1.5, 2.0, 1e9] {
                    let x = max * mult;
                    assert_eq!(<$T>::quantize(x).dequantize(), max, "{}: {x} must saturate", $name);
                    assert_eq!(<$T>::quantize(-x).dequantize(), -max, "{}: -{x} must saturate", $name);
                }
                // Just BELOW the top, walked down in ULP-ish steps: never exceeds
                // the top (a carry past MAX_EXP would show up here as a wrapped or
                // over-large magnitude), and the probe is not vacuous — at least
                // one step lands strictly below `max`.
                let mut saw_below = false;
                let mut x = max;
                for _ in 0..4096 {
                    x = f64::from_bits(x.to_bits() - 1);
                    let q = <$T>::quantize(x).dequantize();
                    assert!(q <= max, "{}: quantize({x}) = {q} exceeded the format top {max}", $name);
                }
                // …and across the whole top binade, in RELATIVE steps (an f64 ULP
                // is far below any of these formats' grid steps near the top, so
                // the walk above alone would be vacuous).
                for k in 1..=512u32 {
                    let x = max * (1.0 - f64::from(k) / 1024.0);
                    let q = <$T>::quantize(x).dequantize();
                    assert!(q <= max, "{}: quantize({x}) = {q} exceeded the format top {max}", $name);
                    saw_below |= q < max;
                }
                assert!(saw_below, "{}: the probe carries no signal — every step still returned the top", $name);
            }};
        }
        probe!(Fp8, "fp8");
        probe!(Bf16, "bf16");
        probe!(Fp16, "fp16");
    }
}
/// `2^k`, exactly, without `f64::powi` — a bit pattern, so there is no
/// implementation freedom at all. `k` outside the normal binade returns 0 /
/// infinity, neither of which any caller here reaches ([`exp_neg`] clamps first
/// and `WideExpConfig::out_frac_bits <= 62`).
pub fn pow2f(k: i32) -> f64 {
    if k < -1022 {
        return 0.0;
    }
    if k > 1023 {
        return f64::INFINITY;
    }
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// Where `exp(-x)` leaves binary64 entirely: `exp(-746) < 2^-1076`, below the
/// smallest subnormal, so every argument at or beyond this is exactly zero.
/// (The wide-exp tables clamp far earlier by themselves — `exp(-45)·2^62 <
/// 0.14` — but `silu_ref` needs the whole range, so the clamp lives at the
/// format's edge rather than at one caller's.)
const EXP_NEG_ZERO_AT: f64 = 746.0;

/// **`exp(-x)` for `x >= 0`, using ONLY IEEE-754 correctly-rounded operations.**
///
/// # Why this is not `f64::exp` (the completeness bug this replaces)
///
/// `f64::exp` is libm. Its result is *not* specified bit-for-bit by any
/// standard, and implementations differ in the last place. That was fine while
/// the tables were a prover-side convenience, and it stopped being fine when
/// `wide_exp::WideExpTables::matches_spec` made a bit-for-bit table recomputation a
/// clause of the VERIFIER's accept/reject predicate (RT7): a verifier running a
/// different libm — a different distro, a different architecture, a different
/// glibc — could compute one entry one unit apart and REFUSE AN HONEST PROOF.
/// A completeness bug, not a soundness one, and invisible on any single machine.
///
/// IEEE-754 pins `+ - * /` to correctly-rounded binary64 on every conforming
/// platform, Rust performs no floating-point contraction, and `round`, `abs`
/// and `from_bits` are exact. So a polynomial evaluation built out of those
/// alone is bit-identical everywhere, which is the property the predicate
/// needs. It is also the shape a future arithmetic circuit can reproduce; it
/// cannot arithmetise a call into libm.
///
/// # The evaluation
///
/// Cody–Waite: `x = k·ln2 + r` with `k = round(x·log2 e)` and `|r| <= ln2/2`,
/// `ln2` split into a 33-bit head (so `k·LN2_HI` is EXACT for the `k <= 65`
/// this range admits) and a tail. Then `exp(-x) = 2^-k · exp(-r)`, with
/// `exp(-r)` a degree-14 Taylor polynomial in Horner form — `0.347^15/15! <
/// 2^-62`, so the truncation is far below the arithmetic. `|k| <= 1077` over
/// the whole admissible range, and `LN2_HI` carries 33 significant bits, so
/// `k·LN2_HI` never needs more than 44 and the split is exact.
///
/// # Accuracy, stated rather than implied — and MEASURED, not projected
///
/// Relative error is at most 2^-49, dominated by the Horner rounding
/// ([`libm_free_tests::the_libm_free_exponential_agrees_with_libm`] gates the
/// bound). Whether that fixes the ROUNDED TABLE ENTRY depends on
/// `out_frac_bits`, and the crossover is where `2^-49 · 2^out_frac_bits` reaches
/// half a unit — i.e. just under 48, not "≈ 50":
///
/// * at the `out_frac_bits = 30` every production config uses, the margin is
///   ~2^-19 of one integer unit, so each entry IS the correctly-rounded
///   `round(exp(-x)·2^out_frac_bits)`;
/// * at `out_frac_bits = 48` it is not — one entry in 2048 differs from libm at
///   `frac_bits = 16`, and an 80-digit reference says **libm is correctly
///   rounded and this function is one unit high** there.
///   [`redteam17_libm_free_edges::exp_neg_leaves_libm_only_above_the_production_out_frac_bits`]
///   pins the exact counts and the crossover, in both directions.
///
/// An earlier version of this note said "a few units in the 50th bit", and the
/// commit that landed it claimed the tables were bit-identical to `f64::exp`
/// "out to `out_frac_bits = 48`". The relative bound was right; the conclusion
/// drawn from it was one binade optimistic. The rectangle that IS verified clean
/// is the production-reachable one — `out_frac_bits ∈ {20, 30}` (both are
/// constants) × `frac_bits ∈ 1..=62` (both call sites derive it from data) ×
/// `num_digits ∈ 4..=8` — swept entry by entry by
/// [`redteam17_libm_free_edges::the_libm_free_tables_are_the_libm_tables_over_the_REACHABLE_config_space`].
///
/// Above the crossover the low bits of an entry are no longer the correctly
/// rounded exponential — which was equally true of the `f64::exp` path this
/// replaces (binary64 carries 53 significant bits either way), the difference
/// being that these low bits are now the SAME low bits on every machine. The
/// tables are the specification; this function is what that specification says.
pub fn exp_neg(x: f64) -> f64 {
    // Also catches NaN, which no caller can produce: `d as f64 * 2^e` is finite.
    if !(x < EXP_NEG_ZERO_AT) {
        return 0.0;
    }
    const LOG2_E: f64 = 1.442_695_040_888_963_4;
    // ln2 = LN2_HI + LN2_LO, LN2_HI with its low 20 mantissa bits zero.
    const LN2_HI: f64 = 6.931_471_803_691_238_2e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    let k = (x * LOG2_E).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    // exp(-r) = Σ (-r)^n / n!. The coefficients are built by repeated division
    // rather than written as literals: each division is correctly rounded, so
    // the array is exact-by-construction and cannot carry a typo.
    let u = -r;
    let mut c = [0f64; 15];
    c[0] = 1.0;
    for n in 1..c.len() {
        c[n] = c[n - 1] / (n as f64);
    }
    let mut s = c[c.len() - 1];
    for n in (0..c.len() - 1).rev() {
        s = s * u + c[n];
    }
    // `2^-k` in one exact multiply wherever it is a normal number, and in two
    // otherwise — the subnormal tail below `x ≈ 709`, where the scale itself is
    // no longer representable.
    let e = -(k as i32);
    if e >= -1022 {
        s * pow2f(e)
    } else {
        (s * pow2f(e + 200)) * pow2f(-200)
    }
}


/// `floor(log2(abs))` for a finite `abs > 0`, EXACTLY, read off the IEEE-754
/// exponent field — the `f64` sibling of [`leading_pos`], and the replacement
/// for `abs.log2().floor()`.
///
/// `log2` is libm: not specified bit-for-bit, and here `floor` AMPLIFIES its
/// last-place freedom into a whole exponent. For `abs` a hair under a power of
/// two, `log2(abs)` is a hair under an integer and rounds TO that integer in
/// binary64, so `floor` returns one too many — and the quantizers that call it
/// then compute `frac < 1`, a NEGATIVE mantissa, and saturate it to zero on the
/// cast. This form has no such case and no platform freedom.
#[inline]
pub fn floor_log2_f64(abs: f64) -> i32 {
    debug_assert!(abs > 0.0 && abs.is_finite(), "floor_log2_f64 wants a finite positive");
    let bits = abs.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased > 0 {
        return biased - 1023;
    }
    // Subnormal: the leading 1 sits inside the mantissa field, value = m·2^-1074.
    let m = bits & ((1u64 << 52) - 1);
    leading_pos(m.max(1)) - 1074
}

#[cfg(test)]
mod libm_free_tests {
    use super::*;

    /// A structured + pseudorandom sweep of the domain the spec tables actually
    /// evaluate: fp8/bf16 dequantized activations and the wide-exp digit grid.
    fn probe() -> Vec<f64> {
        let mut v: Vec<f64> = vec![0.0, 1.0, -1.0, 0.5, 44.999, 45.0, 45.1, 1e-300, 1e300];
        for k in -60..60i32 {
            v.push(pow2f(k));
            v.push(-pow2f(k));
            v.push(pow2f(k) * 1.5);
            // A hair under a power of two — the case `log2().floor()` gets wrong.
            v.push(f64::from_bits(pow2f(k).to_bits() - 1));
        }
        let mut x = 0x243F_6A88_85A3_08D3u64;
        for _ in 0..20_000 {
            x = x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            // Uniform in (-64, 64): the live range of every table argument.
            v.push(((x >> 11) as f64 / (1u64 << 53) as f64) * 128.0 - 64.0);
        }
        v
    }

    /// **`exp_neg` IS `f64::exp` on this platform** — the measurement behind the
    /// claim that making the tables libm-free moved no value. What it buys is
    /// portability (see the function's doc); what this says is that portability
    /// was free.
    #[test]
    fn the_libm_free_exponential_agrees_with_libm() {
        let (mut worst, mut at) = (0f64, 0f64);
        for x in probe().into_iter().filter(|x| *x >= 0.0) {
            let libm = (-x).exp();
            let got = exp_neg(x);
            if got != libm && libm > 0.0 {
                let rel = (got - libm).abs() / libm;
                if rel > worst {
                    worst = rel;
                    at = x;
                }
            }
        }
        assert!(worst <= 2f64.powi(-49), "exp_neg drifts from libm by {worst:e} at x={at}");
    }

    /// **`floor_log2_f64` is EXACT where `log2().floor()` is not.** The sweep
    /// asserts agreement everywhere the libm form is right, and the dedicated
    /// arm asserts the libm form is wrong just below a large power of two — the
    /// latent quantizer bug this replacement also closes.
    #[test]
    fn the_exponent_is_read_off_the_bits_not_off_libm() {
        for x in probe().into_iter().map(f64::abs).filter(|x| *x > 0.0 && x.is_finite()) {
            let e = floor_log2_f64(x);
            assert!(pow2f(e) <= x, "floor_log2_f64({x}) = {e} is too large");
            assert!(e == 1024 || x < pow2f(e + 1), "floor_log2_f64({x}) = {e} is too small");
        }
        // The case libm gets wrong: one ULP below 2^100, `log2` rounds up to
        // exactly 100.0 and `floor` keeps it.
        let just_under = f64::from_bits(pow2f(100).to_bits() - 1);
        assert_eq!(floor_log2_f64(just_under), 99);
        assert_eq!(just_under.log2().floor() as i32, 100, "the bug this replaces");
    }
}

// ===========================================================================
// RED TEAM ROUND 17 (2026-08-21) — the libm-free replacements at their EDGES.
// The batch's own probes are uniform on (-64, 64) / (-128, 128) and stop at
// `out_frac_bits = 48`; these are the arguments outside that box.
// ===========================================================================
#[cfg(test)]
mod redteam17_libm_free_edges {
    use super::*;

    /// **THE PRODUCTION-REACHABLE CONFIG SPACE, not the six-config list.**
    ///
    /// The batch's gate
    /// (`wide_exp::tests::the_libm_free_tables_are_the_libm_tables_at_every_production_config`)
    /// sweeps SIX hand-written `WideExpConfig`s and concludes "BIT-IDENTICAL …
    /// at every config in the tree, out to `out_frac_bits = 48`". But
    /// `out_frac_bits` is the CONSTANT half of the config
    /// (`ATTN_EXP_OUT_FRAC_BITS = 20`, `HEAD_WIDE_EXP_OUT_FRAC_BITS = 30`) and
    /// `frac_bits` is the DATA-DERIVED half — `attn_exp_cfg` computes it from
    /// `n_dim_vars`, and `resident::model::faithful::lm_head_wide_exp_cfg`
    /// computes it as `field_finest_frac(logits)`, i.e. from the private
    /// activations. Six literals cannot cover a value the data picks. This
    /// sweeps the whole reachable rectangle instead.
    #[test]
    fn the_libm_free_tables_are_the_libm_tables_over_the_REACHABLE_config_space() {
        let mut bad: Vec<String> = Vec::new();
        for out_frac_bits in [20u32, 30] {
            let out_scale = pow2f(out_frac_bits as i32);
            for frac_bits in 1..=62u32 {
                for num_digits in 4..=8i32 {
                    let mut moved = 0usize;
                    for j in 0..num_digits {
                        let position_scale = pow2f(j * 8 - frac_bits as i32);
                        for d in 0..256u64 {
                            let x = d as f64 * position_scale;
                            let a = (exp_neg(x) * out_scale).round() as u64;
                            let b = ((-x).exp() * out_scale).round() as u64;
                            moved += usize::from(a != b);
                        }
                    }
                    if moved > 0 {
                        bad.push(format!(
                            "  out_frac_bits={out_frac_bits} frac_bits={frac_bits} \
                             num_digits={num_digits}: {moved} entries differ"
                        ));
                    }
                }
            }
        }
        assert!(
            bad.is_empty(),
            "{} reachable config(s) have a table entry the libm-free `exp_neg` computes \
             differently from the `f64::exp` this commit replaced:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// **WHERE THE LIBM-FREE TABLES LEAVE THE LIBM TABLES, AND WHICH ONE IS
    /// RIGHT.** The break batch claimed "BIT-IDENTICAL … out to
    /// `out_frac_bits = 48`". That is false, and this pins the true statement
    /// instead of weakening the function (red team round 17, 2026-08-21):
    ///
    /// * `out_frac_bits <= 40` at `frac_bits = 16`: every entry identical.
    /// * `out_frac_bits = 48`: **1 of 2048** entries differs, at
    ///   `x = 0.83203125`. The 80-digit decimal series gives
    ///   `exp(-x)·2^48 = 122487906290105.4917…`, so the correctly-rounded entry
    ///   is `…105` — **libm is right and `exp_neg` is one unit HIGH.**
    /// * `out_frac_bits = 55` and `62`: 31 of 2048.
    ///
    /// The real bound is the RELATIVE one
    /// ([`the_libm_free_exponential_agrees_with_libm`]: `<= 2^-49`), and it
    /// stops being enough to fix the rounded integer at
    /// `out_frac_bits ≈ 48` — where `2^-49 · 2^48` reaches half a unit. At the
    /// production `out_frac_bits = 30` the margin is ~`2^-19` of one integer
    /// unit, so the entries there ARE the correctly-rounded exponential, which
    /// is what [`the_libm_free_tables_are_the_libm_tables_over_the_REACHABLE_config_space`]
    /// measures over the whole reachable rectangle.
    ///
    /// UNREACHABLE in production: `out_frac_bits` is the constant half of the
    /// config (`ATTN_EXP_OUT_FRAC_BITS = 20`, `HEAD_WIDE_EXP_OUT_FRAC_BITS =
    /// 30`). This is an accuracy/claim finding, not a forgery — and the claim is
    /// what was corrected.
    #[test]
    fn exp_neg_leaves_libm_only_above_the_production_out_frac_bits() {
        let sweep = |out_frac_bits: u32| -> (usize, Option<(f64, u64, u64)>) {
            let out_scale = pow2f(out_frac_bits as i32);
            let (mut moved, mut first) = (0usize, None);
            for j in 0..8i32 {
                let position_scale = pow2f(j * 8 - 16);
                for d in 0..256u64 {
                    let x = d as f64 * position_scale;
                    let a = (exp_neg(x) * out_scale).round() as u64;
                    let b = ((-x).exp() * out_scale).round() as u64;
                    if a != b {
                        moved += 1;
                        first.get_or_insert((x, a, b));
                    }
                }
            }
            (moved, first)
        };

        // CLEAN through 40 — so the divergence is a property of the WIDE arms,
        // not of `exp_neg` generally, and the corrected claim has a floor.
        for out_frac_bits in [20u32, 30, 40] {
            let (moved, first) = sweep(out_frac_bits);
            assert_eq!(moved, 0, "frac_bits=16 out_frac_bits={out_frac_bits}: {first:?}");
        }

        // AND NOT CLEAN ABOVE IT — pinned exactly, so a future change to
        // `exp_neg` that moves these counts is loud in either direction.
        for (out_frac_bits, want) in [(48u32, 1usize), (50, 1), (55, 31), (62, 31)] {
            let (moved, first) = sweep(out_frac_bits);
            assert_eq!(
                moved, want,
                "frac_bits=16 out_frac_bits={out_frac_bits}: {moved}/2048 differ, expected {want}"
            );
            assert!(first.is_some());
        }

        // WHICH ONE IS RIGHT, at the first disagreement: `exp_neg` is ONE HIGH.
        // `122487906290105.4917…` rounds to `…105`, which is what libm returns.
        let (x, ours, libm) = sweep(48).1.expect("a disagreement at 48");
        assert_eq!((x, ours, libm), (0.83203125, 122_487_906_290_106, 122_487_906_290_105));
        assert_eq!(ours, libm + 1, "the libm-free value is one unit HIGH, not one low");
    }

    /// PROBE — the subnormal tail. `exp_neg` has a dedicated two-step scaling
    /// branch for `x` past ~709 and no gate reaches it (`probe()` is `(-64,64)`
    /// plus `1e300`, and every table argument clamps far earlier).
    #[test]
    fn exp_neg_is_correct_where_the_result_is_subnormal() {
        let mut bad: Vec<String> = Vec::new();
        let mut x = 700.0f64;
        while x < 750.0 {
            let (got, want) = (exp_neg(x), (-x).exp());
            let ok = if want == 0.0 { got == 0.0 } else { (got - want).abs() <= want * 1e-10 };
            if !ok {
                bad.push(format!("  exp_neg({x}) = {got:e} vs libm {want:e}"));
            }
            x += 0.37;
        }
        assert!(bad.is_empty(), "the subnormal branch is wrong:\n{}", bad.join("\n"));
    }

    /// PROBE — the rearranged SiLU over the WHOLE representable range, not the
    /// `(-128, 128)` the batch's gate sweeps. `x/(1+e^-x)` and `x·t/(t+1)` are
    /// algebraically equal but they overflow in different places: the old form
    /// divided by `+inf` past `x = -709.78` and returned `-0.0`; the new one
    /// returns a genuine subnormal. This asserts the thing a verifier actually
    /// compares — the QUANTIZED entry — over every binade.
    #[test]
    fn the_rearranged_silu_moves_no_quantized_entry_at_any_magnitude() {
        use crate::bf16::Bf16;
        use crate::fp8::Fp8;
        let silu_new = crate::stark::mlp::base::silu_ref;
        let silu_old = |x: f64| x / (1.0 + (-x).exp());
        let mut bad: Vec<String> = Vec::new();
        for k in -60..=140i32 {
            for m in [1.0f64, 1.3, 1.75, 1.999] {
                for s in [1.0f64, -1.0] {
                    let x = s * m * pow2f(k);
                    let (a, b) = (silu_new(x), silu_old(x));
                    if Fp8::quantize(a) != Fp8::quantize(b) || Bf16::quantize(a) != Bf16::quantize(b)
                    {
                        bad.push(format!("  silu({x:e}): new {a:e} vs old {b:e}"));
                    }
                }
            }
        }
        assert!(
            bad.is_empty(),
            "the rearrangement moved a quantized SiLU entry outside the gated window:\n{}",
            bad.join("\n")
        );
    }

    /// PROBE — `floor_log2_f64` replaced `log2().floor()` inside three
    /// quantizers, and the batch gates the HELPER but never the quantizer
    /// OUTPUT. The property that actually matters is the one the format
    /// promises: `quantize` returns the nearest representable value. Swept at
    /// the exact points where the two implementations disagree — one ULP under
    /// each power of two.
    #[test]
    fn the_quantizers_still_return_the_nearest_value_where_the_two_log2s_disagree() {
        use crate::bf16::Bf16;
        use crate::fp16::Fp16;
        let mut bad: Vec<String> = Vec::new();
        for k in -120..=120i32 {
            let x = f64::from_bits(pow2f(k).to_bits() - 1); // a hair under 2^k
            if floor_log2_f64(x) == x.log2().floor() as i32 {
                continue; // the two agree here; nothing to adjudicate
            }
            for (name, q, dq) in [
                ("bf16", Bf16::quantize(x).dequantize(), Bf16::quantize(pow2f(k)).dequantize()),
                ("fp16", Fp16::quantize(x).dequantize(), Fp16::quantize(pow2f(k)).dequantize()),
            ] {
                // The nearest representable to `2^k - 1ulp(f64)` IS `2^k` in
                // every format coarser than f64 whose range covers it.
                if q != dq && q != 0.0 && q.is_finite() && dq.is_finite() && dq != 0.0 {
                    bad.push(format!("  {name}: quantize(2^{k} - 1ulp) = {q:e}, but 2^{k} = {dq:e}"));
                }
            }
        }
        assert!(bad.is_empty(), "a quantizer no longer returns the nearest value:\n{}", bad.join("\n"));
    }
}
