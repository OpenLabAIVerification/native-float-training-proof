//! Goldilocks field p = 2^64 - 2^32 + 1, as an arkworks `PrimeField + FftField`.
//!
//! This is the STARK bet's base field (STARK_BET.md): a 64-bit prime with high
//! 2-adicity (2^32 | p-1, so NTTs up to size 2^32), which is why an RS-encode /
//! Ligero commit is cheap here, and why exact-FP8 wide accumulation (~2^45-2^55
//! with frac/scale discipline) still fits below the modulus. The whole argument
//! layer (sumcheck, chained ops, EvalClaim, commit-nothing GKR) is field-generic,
//! so it runs over this type unchanged; only the PCS (`hash_pcs::MultilinearPcs`)
//! swaps from BN254/Pedersen to a hash-based scheme over this field.
//!
//! Previously copy-pasted in examples/{stark_compose,gpu_hash_bench,pcs_open_bench};
//! promoted here so the production path can be instantiated over Goldilocks.

use ark_ff::{Fp2, Fp2Config, Fp64, MontBackend, MontConfig, MontFp};

/// Goldilocks modulus 2^64 - 2^32 + 1; multiplicative generator 7.
#[derive(MontConfig)]
#[modulus = "18446744069414584321"]
#[generator = "7"]
pub struct GoldilocksConfig;

/// The Goldilocks field element type.
pub type Goldilocks = Fp64<MontBackend<GoldilocksConfig, 1>>;

/// Degree-2 extension GF(p²) = Goldilocks[X]/(X² − 7). 7 is a quadratic
/// non-residue mod p (Euler: 7^((p−1)/2) = −1), so X²−7 is irreducible; this is
/// the same extension Plonky2 uses. WS4 (STARK_BET soundness): the WITNESS lives
/// in base Goldilocks, but Fiat–Shamir CHALLENGES must be drawn from THIS field
/// so the Schwartz–Zippel error per check is ~deg/p² ≈ 2^-127 instead of the
/// base field's ~2^-63, giving cryptographic soundness over the whole argument.
pub struct Goldilocks2Config;

impl Fp2Config for Goldilocks2Config {
    type Fp = Goldilocks;
    /// X² − 7 (7 is a non-residue mod Goldilocks).
    const NONRESIDUE: Goldilocks = MontFp!("7");
    /// Frobenius on Fp2: c1 ↦ c1 · 7^((p−1)/2) = c1 · (−1). So [1, p−1].
    const FROBENIUS_COEFF_FP2_C1: &'static [Goldilocks] =
        &[MontFp!("1"), MontFp!("18446744069414584320")];
}

/// The Goldilocks degree-2 extension element type (challenge field).
pub type Goldilocks2 = Fp2<Goldilocks2Config>;

/// Draw a Fiat–Shamir challenge in the degree-2 extension: two independent base
/// squeezes form `c0 + c1·X`. This is the mechanism WS4's soundness upgrade uses
/// (challenges in GF(p²); witness stays in Goldilocks).
pub fn challenge_goldilocks2(transcript: &mut crate::transcript::Transcript) -> Goldilocks2 {
    let c0: Goldilocks = transcript.challenge_field_element();
    let c1: Goldilocks = transcript.challenge_field_element();
    Goldilocks2::new(c0, c1)
}

/// **THE ONE `lift`.** Embed a base element into the extension: `b ↦ b + 0·X`.
///
/// This one line had **23 definitions** across the two crates under three names
/// (`lift` ×20, `lift2` ×2, `lift_n` ×1) with byte-identical bodies. The modules
/// that used to spell it out now re-export it, so every one of the ~194 call
/// sites is unchanged and `grep 'fn lift'` returns exactly this.
#[inline]
pub fn lift(b: Goldilocks) -> Goldilocks2 {
    Goldilocks2::new(b, <Goldilocks as ark_ff::Zero>::zero())
}

/// **THE ONE eq TENSOR.** `eq(z, ·)` weights as a full tensor product,
/// **little-endian**: `out[i] = Π_j (bit_j(i) ? z[j] : 1−z[j])`, so `z[0]` is the
/// LSB variable — the indexing `DenseMultilinearExtension`,
/// `sumcheck_ext::eval_base_at_ext` and the Ligero row/col split all assume.
/// Being a full tensor product, it factors at any prefix/suffix split, which is
/// what lets Ligero reshape a poly into a matrix.
///
/// # One body, and why it is the serial one
///
/// Fourteen definitions of this collapsed here — over the base field
/// (`PrimeField`), over `GF(p²)`, and generically — because their bodies agreed
/// on the only thing that can differ: **accumulation order**. Each output is an
/// independent product `((1·f_0)·f_1)···f_{n−1}` taken left-to-right in `j`; no
/// axis is contracted, so nothing here is order-sensitive in the way a sum-check
/// fold is. The three spellings that existed (`lo.chain(hi)`, push-all-lo then
/// push-all-hi, and a `rayon::join` over the two halves) compute that same
/// product per element and are therefore **bit-identical**, not merely equal.
///
/// One of the collapsed copies (`stark::attn::ext`) was `rayon::join`-parallel and
/// commented as "the prove hot path". **It is not the survivor, deliberately.**
/// All seven instrumented copies together measured **0.19 s of an 81.8 s step =
/// 0.23%** (`BOX_RUNBOOK_V2.md` §9.9), and the parallel copy is slower per call
/// at the arities this prover actually uses: `rayon::join` forks exactly twice
/// regardless of `n`, so it buys at most 2× on the last doubling and pays task
/// overhead on every one of the ~`n` iterations before it, most of which are
/// tiny. Serial is the correct default; a caller that ever needs otherwise
/// should parallelise the *consumer*, not this.
///
/// **THE 0.23 % IS SHAPE-BOUND AND THE PARAGRAPH ABOVE DID NOT SAY SO (#69).**
/// It is a TRAINING-step figure; at the reference INFERENCE shape `1×4096×1`
/// the same function measured **532.861 s = 39.6 % of a 1346.283 s prove
/// wall**, a 172× difference in share. The serial-vs-parallel verdict is
/// therefore UNSUPPORTED at that shape, not settled — but it also stopped
/// mattering: `stark::attn::ext::prove_batch_slots_ext` was rebuilding a
/// bit-identical tensor once per claim for claims that share a point, and
/// deduplicating those calls is worth more than making any one of them faster.
/// What survives here is the allocation fix (body below).
///
/// **PARALLEL ABOVE [`crate::stark::requant_ext::PAR_MIN`] OUTPUT ELEMENTS (#109 P1).**
/// The paragraph above was right that dedup beat speed, and then the speed came
/// due: after #69 the body was still single-threaded and still ran 7× per fused
/// wide-exp block at up to `2^23` elements — `sub.eq` 85.5 s/layer on 32 vCPU
/// against 88.3 s/layer on 13, i.e. flat in threads. The parallel arm is the
/// TENSOR SPLIT `eq(z) = eq(z_hi) ⊗ eq(z_lo)`: two serial half-builds of
/// `2^(n/2)` elements, then ONE indexed `map`+`collect` writing
/// `out[i] = hi[i >> h] · lo[i & (2^h − 1)]` — one multiply per element and no
/// serial `vec![0; 2^n]` pre-fill (the `collect` writes straight into the
/// allocation from every worker). `examples/eqpar_ab.rs` measured it against a
/// `par_chunks_mut` split, a per-index product and a level-parallel doubling;
/// the numbers are in `PERF_LOG.md`'s #109 row.
///
/// **Same vector, bit for bit — for a reason, and with a gate.** Every element
/// is the product of the same `n` factors `f_k ∈ {1−z_k, z_k}`; the split only
/// re-brackets it as `(Π_{k≥h} f_k)·(Π_{k<h} f_k)`, and a product in a
/// commutative field is exactly associative (unlike a float sum). Index order
/// is pinned by the indexed `collect`, not by the scheduler. The FS transcript
/// cannot move because this tensor is prover-internal — but that is not what
/// is relied on: `the_parallel_eq_weights_is_the_serial_body_element_for_element`
/// compares it positionally against [`eq_weights_serial`] (the pre-#109 body,
/// verbatim).
pub fn eq_weights<F: ark_ff::Field>(z: &[F]) -> Vec<F> {
    use rayon::prelude::*;
    // SUB-LEAF KEY (`sub.eq`) — one key now that there is one body. It replaces
    // the seven per-site keys (`sub.eq.{attn_par,reduce,mlp,norm,train,pcs_base,
    // pcs_gl2}`) that existed to answer "which copy is hot"; that question is
    // answered and the answer was "none of them".
    crate::profile::timed("sub.eq", || {
        if (1usize << z.len()) < crate::stark::requant_ext::PAR_MIN {
            return eq_weights_serial(z);
        }
        let h = z.len() / 2;
        let (lo, hi) = (eq_weights_serial(&z[..h]), eq_weights_serial(&z[h..]));
        let mask = lo.len() - 1;
        (0..1usize << z.len()).into_par_iter().map(|i| hi[i >> h] * lo[i & mask]).collect()
    })
}

/// The pre-#109 serial body of [`eq_weights`], VERBATIM (minus the `sub.eq`
/// key, which the caller holds). It is the small-vector arm and the half-build
/// of the parallel arm, and it is the reference the parallel arm is gated
/// against — `pub` so `examples/eqpar_ab.rs` can time it as the baseline.
#[doc(hidden)]
pub fn eq_weights_serial<F: ark_ff::Field>(z: &[F]) -> Vec<F> {
    // ONE allocation. The old body did three `collect`s per doubling — `lo`,
    // `hi`, and the `chain` that rebuilt `v` — so the last doubling alone
    // moved `3·2^n` elements to produce `2^n`. Expanding in place, descending
    // (`hi` lands at `len+i`, which the live prefix has not reached), writes
    // each output once and reallocates never.
    //
    // Bit-identical to that body for the reason the doc above already gives:
    // every element is still the same independent left-to-right product
    // `((1·f_0)·f_1)···f_{n−1}`, at the same index. `eq_weights_is_the_three_
    // allocation_body_bit_for_bit` is the gate.
    let mut v = vec![F::ONE; 1usize << z.len()];
    let mut len = 1usize;
    for &zi in z {
        let om = F::ONE - zi;
        for i in (0..len).rev() {
            let e = v[i];
            v[len + i] = e * zi;
            v[i] = e * om;
        }
        len <<= 1;
    }
    v
}

/// **THE ONE eq EVALUATION.** `eq(a, b) = Π_j [a_j·b_j + (1−a_j)(1−b_j)]` — the
/// multilinear equality indicator evaluated at two points, which a verifier needs
/// in order to evaluate an eq-weight MLE without materializing
/// [`eq_weights`]'s `2^n` tensor.
///
/// # One body, and the soundness precondition — which is NOT the tensor's
///
/// Nine definitions collapsed here (`rope::eq_at`, `hadamard::{eq_at, eq_at_ext}`,
/// `resident::reduce::eq_at`, `stark::attn::base::eq_eval`, `stark::attn::ext::eq_eval_ext`,
/// and `eq_point` in each of `logup`, `logup_float_cast`, `committed_cast`).
///
/// [`eq_weights`] justified its merge with "no axis is contracted". **That
/// argument does NOT transfer, and reusing it here would have been wrong**: this
/// function DOES contract — it folds a product over the coordinate index `j`.
/// The merge is bit-identical for a different and narrower reason:
///
/// 1. The contraction is a product in a **commutative field**, which is exactly
///    associative. Unlike a floating-point sum, and unlike a sum-check fold —
///    where the order is a *variable binding* order and changing it changes
///    which polynomial you are evaluating, not merely the rounding — reordering
///    these factors returns the identical field element.
/// 2. All nine bodies were already left-to-right in `j` from `one`
///    (`.product()` on an ark-ff iterator and `.fold(one, |acc, x| acc * x)`
///    agree), so no reordering actually occurs.
/// 3. Each factor is **symmetric in `(a_j, b_j)`**, so the two zip directions
///    that existed in the nine are the same function.
///
/// # The length policy is the strictest of the nine, deliberately
///
/// All nine used `zip`, which truncates to the shorter operand; three added a
/// `debug_assert_eq!` on top. The union is kept. Release behaviour is unchanged
/// at every site; six sites gain the debug check they lacked.
///
/// `stark::attn::ext::eq_eval_ext`'s copy of that `debug_assert` is cited by
/// `verifier_twin_pins.rs` PIN 1c and by `zkml_verifier::sound_inference` as the
/// canonical example of "a truncating `zip` behind a release-no-op assert". It is
/// the same assert; it lives here now.
pub fn eq_eval<F: ark_ff::Field>(a: &[F], b: &[F]) -> F {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(F::ONE, |acc, (&x, &y)| acc * (x * y + (F::ONE - x) * (F::ONE - y)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{FftField, Field, One, PrimeField, Zero};

    /// THE GATE for the merged [`eq_eval`] (2026-08-12, the nine-copy collapse).
    ///
    /// Cross-checks it against an INDEPENDENT algorithm — [`eq_weights`], which
    /// builds the whole `2^n` tensor by repeated doubling and never forms a
    /// per-coordinate factor — at every boolean index and at random points, over
    /// BOTH the base field and `GF(p²)`. The two share no code, so agreement is
    /// evidence and not a tautology. Also pins the two properties every caller
    /// relies on: `eq` is the Kronecker delta on the hypercube, and it is
    /// symmetric in its arguments (the nine merged copies zipped both ways).
    #[test]
    fn eq_eval_agrees_with_the_eq_weights_tensor_and_is_symmetric() {
        fn check<F: Field>(pts: &[Vec<F>]) {
            for z in pts {
                let n = z.len();
                let w = eq_weights(z);
                for i in 0..(1usize << n) {
                    // little-endian bit expansion of i, matching eq_weights
                    let bits: Vec<F> =
                        (0..n).map(|j| if (i >> j) & 1 == 1 { F::ONE } else { F::ZERO }).collect();
                    assert_eq!(eq_eval(z, &bits), w[i], "eq_eval != eq_weights[{i}] at n={n}");
                    // Kronecker delta when BOTH points are boolean.
                    for k in 0..(1usize << n) {
                        let kb: Vec<F> = (0..n)
                            .map(|j| if (k >> j) & 1 == 1 { F::ONE } else { F::ZERO })
                            .collect();
                        let want = if i == k { F::ONE } else { F::ZERO };
                        assert_eq!(eq_eval(&bits, &kb), want, "delta failed at ({i},{k}) n={n}");
                    }
                }
                // Symmetric at a non-boolean second point.
                let r: Vec<F> = (0..n).map(|j| F::from(7u64 + j as u64) * F::from(3u64)).collect();
                assert_eq!(eq_eval(z, &r), eq_eval(&r, z), "eq_eval is not symmetric at n={n}");
            }
        }
        // n = 0 (empty product = 1) through 4, at points that are neither 0 nor 1.
        let base: Vec<Vec<Goldilocks>> = (0..=4)
            .map(|n| (0..n).map(|j| Goldilocks::from(11u64 + 5 * j as u64)).collect())
            .collect();
        assert_eq!(eq_eval::<Goldilocks>(&[], &[]), Goldilocks::ONE, "empty product must be 1");
        check(&base);
        let ext: Vec<Vec<Goldilocks2>> = (0..=3)
            .map(|n| {
                (0..n)
                    .map(|j| {
                        Goldilocks2::new(
                            Goldilocks::from(4u64 + j as u64),
                            Goldilocks::from(9u64 + 2 * j as u64),
                        )
                    })
                    .collect()
            })
            .collect();
        check(&ext);
    }

    #[test]
    fn modulus_and_two_adicity() {
        // p - 1 = 2^32 * (2^32 - 1), so the 2-adic valuation is exactly 32.
        assert_eq!(
            Goldilocks::MODULUS.to_string(),
            "18446744069414584321",
            "Goldilocks modulus"
        );
        assert!(
            <Goldilocks as FftField>::TWO_ADICITY >= 27,
            "need enough 2-adicity for the RS-encode domains we use"
        );
    }

    #[test]
    fn field_arithmetic_roundtrips() {
        let a = Goldilocks::from(123456789u64);
        let b = Goldilocks::from(987654321u64);
        assert_eq!((a + b) - b, a);
        assert_eq!((a * b) * b.inverse().unwrap(), a);
        assert_eq!(Goldilocks::one() * a, a);
        assert_eq!(Goldilocks::zero() + a, a);
    }

    #[test]
    fn fft_domain_exists_at_scale() {
        // A rate-2 RS encode of a 2^20 message needs a 2^21 evaluation domain.
        use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
        assert!(Radix2EvaluationDomain::<Goldilocks>::new(1 << 21).is_some());
    }

    #[test]
    fn extension_is_a_degree2_field() {
        use super::{Goldilocks2, Goldilocks2Config};
        use ark_ff::{Field, Fp2Config};
        // 7 must be a non-residue: no base element squares to 7.
        let seven = Goldilocks::from(7u64);
        assert_eq!(Goldilocks2Config::NONRESIDUE, seven);
        assert_eq!(seven.legendre().is_qr(), false, "7 must be a non-residue mod p");
        // X (= 0 + 1·X) squares to the non-residue 7 (that's how X²−7=0 defines it).
        let x = Goldilocks2::new(Goldilocks::zero(), Goldilocks::one());
        assert_eq!(x * x, Goldilocks2::new(seven, Goldilocks::zero()), "X² = 7 in the extension");
        // Arithmetic + inverse roundtrip in the extension.
        let a = Goldilocks2::new(Goldilocks::from(3u64), Goldilocks::from(5u64));
        let b = Goldilocks2::new(Goldilocks::from(11u64), Goldilocks::from(2u64));
        assert_eq!((a * b) * b.inverse().unwrap(), a);
        assert_eq!(a.inverse().unwrap() * a, Goldilocks2::one());
        // Base embeds: a base element as an extension element has zero X-part.
        let e = Goldilocks2::from_base_prime_field(Goldilocks::from(42u64));
        assert_eq!(e, Goldilocks2::new(Goldilocks::from(42u64), Goldilocks::zero()));
    }

    #[test]
    fn extension_challenges_vary_and_leave_base() {
        use super::{challenge_goldilocks2, Goldilocks2};
        use crate::transcript::Transcript;
        use ark_ff::Zero;
        let mut t = Transcript::new(b"ws4-ext-challenge");
        let c1: Goldilocks2 = challenge_goldilocks2(&mut t);
        let c2: Goldilocks2 = challenge_goldilocks2(&mut t);
        assert_ne!(c1, c2, "successive challenges differ");
        // Overwhelmingly the X-part is nonzero, i.e. challenges genuinely leave
        // the base field (that is the whole point of the soundness upgrade).
        assert!(!c1.c1.is_zero() || !c2.c1.is_zero(), "challenges land in the extension, not base");
    }

    /// GATE (#109 P1): the parallel [`eq_weights`] is the serial body
    /// [`eq_weights_serial`], element for element, AT EVERY INDEX — a positional
    /// compare, not a multiset or sum compare, so a permuted output is red.
    ///
    /// The tensor is prover-internal, so the FS transcript could not move even
    /// if it were wrong; this test is what says it is not. Sizes `2^10..=2^20`
    /// straddle `PAR_MIN = 2^12` (below: the serial arm; at and above: the split)
    /// and rayon's split points, at odd and even `n` (the split is `⌊n/2⌋`, so
    /// odd `n` has unequal halves), both live fields, fresh random points.
    ///
    /// It also pins the two deleted `committed_cast_{lean,logup}::eq_weights_ext`
    /// bodies — TCB_SPLIT_MAP §10.6.2's "BIG-ENDIAN" copies, verbatim below —
    /// to the same vector, which is what licenses delegating them.
    ///
    /// MUTATION-CHECKED (2026-10-02, each run red, then reverted):
    /// `hi[i >> h] * lo[i & mask]` → `hi[i & mask] * lo[i >> h]` (transposed
    /// tensor) red at n=12; `let h = z.len() / 2` → `(z.len() + 1) / 2` with the
    /// halves left at `⌊n/2⌋` (off-by-one split) red at n=13; `.rev()` dropped
    /// from the verbatim big-endian reference red at n=10.
    #[test]
    fn the_parallel_eq_weights_is_the_serial_body_element_for_element() {
        use super::{eq_weights, eq_weights_serial, Goldilocks, Goldilocks2};
        use ark_ff::{Field, UniformRand};
        fn big_endian_named_body(z: &[Goldilocks2]) -> Vec<Goldilocks2> {
            use ark_ff::One;
            type E = Goldilocks2;
            let mut out = vec![E::one()];
            for &zi in z.iter().rev() {
                let mut next = Vec::with_capacity(out.len() * 2);
                for &v in &out {
                    next.push(v * (E::one() - zi));
                    next.push(v * zi);
                }
                out = next;
            }
            out
        }
        fn check<F: Field>(rng: &mut impl ark_std::rand::Rng, n: usize) -> Vec<F> {
            let z: Vec<F> = (0..n).map(|_| F::rand(rng)).collect();
            let (got, want) = (eq_weights(&z), eq_weights_serial(&z));
            assert_eq!(got.len(), 1usize << n, "length at n={n}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g, w, "parallel eq_weights differs from serial at n={n}, index {i}");
            }
            z
        }
        let mut rng = ark_std::test_rng();
        for n in 10..=20usize {
            check::<Goldilocks>(&mut rng, n);
            let z = check::<Goldilocks2>(&mut rng, n);
            if n <= 16 {
                let (got, want) = (eq_weights(&z), big_endian_named_body(&z));
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(g, w, "eq_weights differs from the cast_lean body at n={n}, index {i}");
                }
            }
        }
    }

    /// GATE (subeq-0925): the one-allocation in-place `eq_weights` is BIT-IDENTICAL
    /// to the three-`collect` body it replaced. The reference below IS that old
    /// body, verbatim; it exists only to be compared against, element by element.
    ///
    /// `n = 0` (the empty point, which every fused group hits when `n_vars ==
    /// n_slot_vars`) and `n = 1` (the single doubling, where an off-by-one in the
    /// descending expansion would hide) are both in range, and BOTH live field
    /// types are covered — the function is generic over `ark_ff::Field` and the
    /// prover calls it at `Goldilocks` and `Goldilocks2` alike.
    #[test]
    fn eq_weights_is_the_three_allocation_body_bit_for_bit() {
        use super::{eq_weights, Goldilocks, Goldilocks2};
        use ark_ff::{Field, UniformRand};
        fn reference<F: Field>(z: &[F]) -> Vec<F> {
            let mut v = vec![F::ONE];
            for &zi in z {
                let om = F::ONE - zi;
                let lo: Vec<F> = v.iter().map(|&e| e * om).collect();
                let hi: Vec<F> = v.iter().map(|&e| e * zi).collect();
                v = lo.into_iter().chain(hi).collect();
            }
            v
        }
        fn check<F: Field>(rng: &mut impl ark_std::rand::Rng) {
            for n in 0..=10usize {
                let z: Vec<F> = (0..n).map(|_| F::rand(rng)).collect();
                let (got, want) = (eq_weights(&z), reference(&z));
                assert_eq!(got.len(), 1usize << n, "length at n={n}");
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(g, w, "eq_weights differs at n={n}, index {i}");
                }
            }
        }
        let mut rng = ark_std::test_rng();
        check::<Goldilocks>(&mut rng);
        check::<Goldilocks2>(&mut rng);
    }
}
