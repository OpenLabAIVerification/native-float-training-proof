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

use ark_ff::{BigInt, Fp, Fp2, Fp2Config, Fp3, Fp3Config, Fp64, MontBackend, MontConfig, MontFp};

/// The arkworks-derived generic Montgomery config: the reference the hand
/// config below must equal on every input (tests and benches only).
#[derive(MontConfig)]
#[modulus = "18446744069414584321"]
#[generator = "7"]
pub struct GoldilocksArkConfig;

/// Reference element type (generic arkworks Montgomery arithmetic).
pub type GoldilocksArk = Fp64<MontBackend<GoldilocksArkConfig, 1>>;

/// Goldilocks modulus 2^64 - 2^32 + 1; multiplicative generator 7. Same
/// Montgomery form (R = 2^64) as [`GoldilocksArkConfig`], so every element is
/// bit-equal; only the arithmetic is specialized. Every result is `< p`.
pub struct GoldilocksConfig;

type B1 = BigInt<1>;
type F1 = Fp64<MontBackend<GoldilocksConfig, 1>>;

const P: u64 = 0xFFFF_FFFF_0000_0001;
/// `2^64 mod p`.
const EPS: u64 = 0xFFFF_FFFF;
/// `p^-1 mod 2^64` (`p * (2^32 + 1) = 2^96 + 1`).
const P_INV: u64 = 0x1_0000_0001;

#[inline(always)]
fn add_mod(a: u64, b: u64) -> u64 {
    let (s, c) = a.overflowing_add(b);
    let (t, bo) = s.overflowing_sub(P);
    // Carry: true sum is s + 2^64, minus p is t (mod 2^64). No carry: keep s if s < p.
    if c || !bo { t } else { s }
}

#[inline(always)]
fn sub_mod(a: u64, b: u64) -> u64 {
    let (d, bo) = a.overflowing_sub(b);
    if bo { d.wrapping_add(P) } else { d }
}

/// `x * 2^-64 mod p` for `x = hi * 2^128 + lo` with `hi < 2^62`; result `< p`.
#[inline(always)]
fn redc(lo: u128, hi: u64) -> u64 {
    let u = (lo as u64).wrapping_mul(P_INV);
    let m = ((u as u128 * P as u128) >> 64) as u64;
    // (x - u*p) / 2^64 = y - m exactly; add p so the value stays positive.
    let y = ((hi as u128) << 64) + (lo >> 64);
    let t = y + P as u128 - m as u128;
    let v = (t as u64) as u128 + ((t >> 64) as u64 as u128) * EPS as u128;
    let vl = v as u64 + ((v >> 64) as u64) * EPS;
    if vl >= P { vl - P } else { vl }
}

/// `7 * x mod p` for `x < p`.
#[inline(always)]
fn mul7(x: u64) -> u64 {
    let y = x as u128 * 7;
    let v = (y as u64) as u128 + ((y >> 64) as u64 as u128) * EPS as u128;
    let vl = v as u64 + ((v >> 64) as u64) * EPS;
    if vl >= P { vl - P } else { vl }
}

#[inline(always)]
fn mont_mul(a: u64, b: u64) -> u64 {
    redc(a as u128 * b as u128, 0)
}

impl MontConfig<1> for GoldilocksConfig {
    const MODULUS: B1 = BigInt([P]);
    const GENERATOR: F1 = Fp::new_unchecked(GoldilocksArkConfig::GENERATOR.0);
    const TWO_ADIC_ROOT_OF_UNITY: F1 =
        Fp::new_unchecked(GoldilocksArkConfig::TWO_ADIC_ROOT_OF_UNITY.0);

    #[inline(always)]
    fn add_assign(a: &mut F1, b: &F1) {
        a.0 .0[0] = add_mod(a.0 .0[0], b.0 .0[0]);
    }
    #[inline(always)]
    fn sub_assign(a: &mut F1, b: &F1) {
        a.0 .0[0] = sub_mod(a.0 .0[0], b.0 .0[0]);
    }
    #[inline(always)]
    fn double_in_place(a: &mut F1) {
        a.0 .0[0] = add_mod(a.0 .0[0], a.0 .0[0]);
    }
    #[inline(always)]
    fn neg_in_place(a: &mut F1) {
        let x = a.0 .0[0];
        a.0 .0[0] = if x == 0 { 0 } else { P - x };
    }
    #[inline(always)]
    fn mul_assign(a: &mut F1, b: &F1) {
        a.0 .0[0] = mont_mul(a.0 .0[0], b.0 .0[0]);
    }
    #[inline(always)]
    fn square_in_place(a: &mut F1) {
        a.0 .0[0] = mont_mul(a.0 .0[0], a.0 .0[0]);
    }
    #[inline]
    fn into_bigint(a: F1) -> B1 {
        BigInt([redc(a.0 .0[0] as u128, 0)])
    }
    /// `a^(p-2)` by a fixed addition chain (73 products); `None` for 0. Equal to the arkworks binary-Euclid
    /// inverse on every input (`hand_inverse_matches_ark`).
    fn inverse(a: &F1) -> Option<F1> {
        let x = a.0 .0[0];
        if x == 0 {
            return None;
        }
        let sq_n = |mut v: u64, n: u32| {
            for _ in 0..n {
                v = mont_mul(v, v);
            }
            v
        };
        // t_k = x^(2^k - 1) in the Montgomery domain
        let t2 = mont_mul(sq_n(x, 1), x);
        let t3 = mont_mul(sq_n(t2, 1), x);
        let t6 = mont_mul(sq_n(t3, 3), t3);
        let t12 = mont_mul(sq_n(t6, 6), t6);
        let t24 = mont_mul(sq_n(t12, 12), t12);
        let t30 = mont_mul(sq_n(t24, 6), t6);
        let t31 = mont_mul(sq_n(t30, 1), x);
        let t32 = mont_mul(sq_n(t31, 1), x);
        // p - 2 = (2^32 - 2) * 2^32 + (2^32 - 1)
        let y = sq_n(t31, 1);
        Some(Fp::new_unchecked(BigInt([mont_mul(sq_n(y, 32), t32)])))
    }
}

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

/// Degree-3 extension GF(p^3) = Goldilocks[X]/(X^3 - 7), `field_id`
/// 0x474C0307 (spec v1.2.5 3.1). 7 is not a cube mod p, so X^3 - 7 is
/// irreducible. ark-ff's cubic multiply is Karatsuba (6 base products) and its
/// inverse is the adjugate form; `goldilocks3_tests` re-derives every constant.
pub struct Goldilocks3Config;

impl Fp3Config for Goldilocks3Config {
    type Fp = Goldilocks;
    const NONRESIDUE: Goldilocks = MontFp!("7");
    /// 7x by a short wide product and one fold, not a Montgomery multiply.
    #[inline(always)]
    fn mul_fp_by_nonresidue_in_place(fe: &mut Goldilocks) -> &mut Goldilocks {
        fe.0 .0[0] = mul7(fe.0 .0[0]);
        fe
    }
    /// `omega^i`, `omega = 7^((p-1)/3) = p - 2^32`: `a^p` scales `c1, c2` by these.
    const FROBENIUS_COEFF_FP3_C1: &'static [Goldilocks] =
        &[MontFp!("1"), MontFp!("18446744065119617025"), MontFp!("4294967295")];
    const FROBENIUS_COEFF_FP3_C2: &'static [Goldilocks] =
        &[MontFp!("1"), MontFp!("4294967295"), MontFp!("18446744065119617025")];
    const TWO_ADICITY: u32 = 32;
    /// `(t - 1) / 2` with `t = (p^3 - 1) / 2^32`, u64 limbs little-endian.
    const TRACE_MINUS_ONE_DIV_TWO: &'static [u64] =
        &[0x80000002fffffffe, 0x80000002fffffffc, 0x7ffffffe];
    /// `7^t`: 7 is a non-residue of GF(p), so of GF(p^3) (odd degree).
    const QUADRATIC_NONRESIDUE_TO_T: Fp3<Self> =
        Fp3::<Self>::new(MontFp!("3607031617444012685"), MontFp!("0"), MontFp!("0"));
}

/// The Goldilocks degree-3 extension element type.
pub type Goldilocks3 = Fp3<Goldilocks3Config>;

/// The port's challenge field: GF(p^2) by default, GF(p^3) under the cargo
/// feature `field_k3` (spec v1.2.5 3.2, "the one switch"). One field per build.
#[cfg(not(feature = "field_k3"))]
pub type Ext = Goldilocks2;
/// The port's challenge field: GF(p^3) in this `field_k3` build.
#[cfg(feature = "field_k3")]
pub type Ext = Goldilocks3;

/// Extension degree of [`Ext`]: 2, or 3 under `field_k3`.
#[cfg(not(feature = "field_k3"))]
pub const EXT_DEGREE: usize = 2;
/// Extension degree of [`Ext`]: 3 in this `field_k3` build.
#[cfg(feature = "field_k3")]
pub const EXT_DEGREE: usize = 3;

/// The coordinates of an [`Ext`] element, coordinate 0 first (no allocation).
#[inline]
pub fn ext_coords(x: &Ext) -> [Goldilocks; EXT_DEGREE] {
    #[cfg(not(feature = "field_k3"))]
    return [x.c0, x.c1];
    #[cfg(feature = "field_k3")]
    return [x.c0, x.c1, x.c2];
}

/// The [`Ext`] element with these coordinates, coordinate 0 first.
#[inline]
pub fn ext_from_coords(c: [Goldilocks; EXT_DEGREE]) -> Ext {
    #[cfg(not(feature = "field_k3"))]
    return Goldilocks2::new(c[0], c[1]);
    #[cfg(feature = "field_k3")]
    return Goldilocks3::new(c[0], c[1], c[2]);
}

/// Whether `x` lies in the base field (every coordinate above 0 is zero).
#[inline]
pub fn ext_is_base(x: &Ext) -> bool {
    ext_coords(x)[1..].iter().all(|c| <Goldilocks as ark_ff::Zero>::is_zero(c))
}

/// `X^i`, the basis element of coordinate `i < EXT_DEGREE` (`X^2 = 7` at k = 2,
/// `X^3 = 7` under `field_k3`).
#[inline]
pub fn ext_basis(i: usize) -> Ext {
    let mut c = [<Goldilocks as ark_ff::Zero>::zero(); EXT_DEGREE];
    c[i] = <Goldilocks as ark_ff::One>::one();
    ext_from_coords(c)
}

/// Draw a Fiat–Shamir challenge in the degree-2 extension: two independent base
/// squeezes form `c0 + c1·X`. This is the mechanism WS4's soundness upgrade uses
/// (challenges in GF(p²); witness stays in Goldilocks).
#[cfg(not(feature = "field_k3"))]
pub fn challenge_goldilocks2(transcript: &mut crate::transcript::Transcript) -> Ext {
    let c0: Goldilocks = transcript.challenge_field_element();
    let c1: Goldilocks = transcript.challenge_field_element();
    Goldilocks2::new(c0, c1)
}

/// The `field_k3` challenge: 1 squeeze with 3 coordinates (v1.3 item 2 shape).
#[cfg(feature = "field_k3")]
pub fn challenge_goldilocks2(transcript: &mut crate::transcript::Transcript) -> Ext {
    let c = transcript.squeeze_coords::<Goldilocks>(3);
    Goldilocks3::new(c[0], c[1], c[2])
}

/// **THE ONE `lift`.** Embed a base element into the extension: `b ↦ b + 0·X`.
///
/// This one line had **23 definitions** across the two crates under three names
/// (`lift` ×20, `lift2` ×2, `lift_n` ×1) with byte-identical bodies. The modules
/// that used to spell it out now re-export it, so every one of the ~194 call
/// sites is unchanged and `grep 'fn lift'` returns exactly this.
#[inline]
pub fn lift(b: Goldilocks) -> Ext {
    <Ext as ark_ff::Field>::from_base_prime_field(b)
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
    // GF(p^3) takes the lazy-reduction product (bit-equal to the arkworks one); any other field the operator.
    #[cfg(feature = "field_k3")]
    {
        let zv = z.to_vec();
        if let Some(ze) = (&zv as &dyn std::any::Any).downcast_ref::<Vec<Goldilocks3>>() {
            let out: Box<dyn std::any::Any> = Box::new(eq_weights_by(ze, |a: Goldilocks3, b: Goldilocks3| mul3_lazy(&a, &b)));
            if let Ok(v) = out.downcast::<Vec<F>>() {
                return *v;
            }
        }
    }
    eq_weights_by(z, |a: F, b: F| a * b)
}

/// [`eq_weights`] with the field product `mul` (an exact product: the caller passes `a * b` or an equal form).
fn eq_weights_by<F: ark_ff::Field>(z: &[F], mul: impl Fn(F, F) -> F + Sync + Copy) -> Vec<F> {
    use rayon::prelude::*;
    // SUB-LEAF KEY (`sub.eq`) — one key now that there is one body. It replaces
    // the seven per-site keys (`sub.eq.{attn_par,reduce,mlp,norm,train,pcs_base,
    // pcs_gl2}`) that existed to answer "which copy is hot"; that question is
    // answered and the answer was "none of them".
    crate::profile::timed("sub.eq", || {
        if (1usize << z.len()) < crate::stark::requant_ext::PAR_MIN {
            return eq_weights_serial_by(z, mul);
        }
        let h = z.len() / 2;
        let (lo, hi) = (eq_weights_serial_by(&z[..h], mul), eq_weights_serial_by(&z[h..], mul));
        let mask = lo.len() - 1;
        (0..1usize << z.len()).into_par_iter().map(|i| mul(hi[i >> h], lo[i & mask])).collect()
    })
}

/// The pre-#109 serial body of [`eq_weights`], VERBATIM (minus the `sub.eq`
/// key, which the caller holds). It is the small-vector arm and the half-build
/// of the parallel arm, and it is the reference the parallel arm is gated
/// against — `pub` so `examples/eqpar_ab.rs` can time it as the baseline.
#[doc(hidden)]
pub fn eq_weights_serial<F: ark_ff::Field>(z: &[F]) -> Vec<F> {
    eq_weights_serial_by(z, |a: F, b: F| a * b)
}

/// The serial body of [`eq_weights`] with the field product `mul`; with `mul = a * b` it is the verbatim
/// pre-#109 body (the comments below are the original's).
fn eq_weights_serial_by<F: ark_ff::Field>(z: &[F], mul: impl Fn(F, F) -> F) -> Vec<F> {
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
            v[len + i] = mul(e, zi);
            v[i] = mul(e, om);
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
    // GF(p^3): the lazy-reduction product (bit-equal to the arkworks one), same factor order.
    #[cfg(feature = "field_k3")]
    if std::any::TypeId::of::<F>() == std::any::TypeId::of::<Goldilocks3>() {
        let as3 = |x: &F| *(x as &dyn std::any::Any).downcast_ref::<Goldilocks3>().expect("type id checked");
        let one = <Goldilocks3 as ark_ff::Field>::ONE;
        let acc = a.iter().zip(b).fold(one, |acc, (x, y)| {
            let (x, y) = (as3(x), as3(y));
            mul3_lazy(&acc, &(mul3_lazy(&x, &y) + mul3_lazy(&(one - x), &(one - y))))
        });
        if let Some(r) = (&acc as &dyn std::any::Any).downcast_ref::<F>() {
            return *r;
        }
    }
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
        use super::{challenge_goldilocks2, ext_is_base, Ext};
        use crate::transcript::Transcript;
        let mut t = Transcript::new(b"ws4-ext-challenge");
        let c1: Ext = challenge_goldilocks2(&mut t);
        let c2: Ext = challenge_goldilocks2(&mut t);
        assert_ne!(c1, c2, "successive challenges differ");
        // Overwhelmingly the X-part is nonzero, i.e. challenges genuinely leave
        // the base field (that is the whole point of the soundness upgrade).
        assert!(!ext_is_base(&c1) || !ext_is_base(&c2), "challenges land in the extension, not base");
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

#[cfg(test)]
mod goldilocks3_tests {
    use super::{Goldilocks, Goldilocks3, Goldilocks3Config};
    use crate::fasr_next::field::{canon, ChallengeField};
    use ark_ff::{Field, Fp3Config, One, UniformRand, Zero};

    const P: u64 = 0xFFFF_FFFF_0000_0001;
    /// sha256 of `src/kats_gl3_v13.txt`; a new KAT is a new file name.
    const KAT_SHA256: &str = "d5efb1b596fd156074951e8c6e4ef1eaeacdcb6e8c63cbe48298d2d9d96bab75";

    fn b(v: u64) -> Goldilocks {
        Goldilocks::from(v)
    }

    fn e(c: [u64; 3]) -> Goldilocks3 {
        Goldilocks3::new(b(c[0]), b(c[1]), b(c[2]))
    }

    fn school(x: Goldilocks3, y: Goldilocks3) -> Goldilocks3 {
        let w = b(7);
        Goldilocks3::new(
            x.c0 * y.c0 + w * (x.c1 * y.c2 + x.c2 * y.c1),
            x.c0 * y.c1 + x.c1 * y.c0 + w * x.c2 * y.c2,
            x.c0 * y.c2 + x.c1 * y.c1 + x.c2 * y.c0,
        )
    }

    /// `t = (p^3 - 1) / 2^32 = (2^32 - 1)(p^2 + p + 1)` as 3 LE u64 limbs.
    fn trace_limbs() -> [u64; 3] {
        let p = P as u128;
        let q = p * p + p + 1; // < 2^128 since p < 2^64 - 2^32 + 2
        let m = (1u128 << 32) - 1;
        let lo = (q as u64 as u128) * m;
        let hi = (q >> 64) * m + (lo >> 64);
        [lo as u64, hi as u64, (hi >> 64) as u64]
    }

    #[test]
    fn goldilocks3_constants_are_rederived() {
        let seven = b(7);
        assert_eq!(Goldilocks3Config::NONRESIDUE, seven);
        // 7 is not a cube: 7^((p-1)/3) != 1, so X^3 - 7 is irreducible.
        let omega = seven.pow([(P - 1) / 3]);
        assert_ne!(omega, Goldilocks::one());
        assert_eq!(omega, b(P - (1u64 << 32)));
        assert_eq!(omega * omega, b((1u64 << 32) - 1));
        let c1 = Goldilocks3Config::FROBENIUS_COEFF_FP3_C1;
        let c2 = Goldilocks3Config::FROBENIUS_COEFF_FP3_C2;
        assert_eq!(c1, &[Goldilocks::one(), omega, omega * omega]);
        assert_eq!(c2, &[Goldilocks::one(), omega * omega, omega]);
        // p^3 - 1 = 2^32 (2^32 - 1)(p^2 + p + 1) and p^2 + p + 1 is odd.
        let t = trace_limbs();
        assert_eq!(t[0] & 1, 1, "t must be odd");
        assert_eq!(Goldilocks3Config::TWO_ADICITY, 32);
        let half = [(t[0] >> 1) | (t[1] << 63), (t[1] >> 1) | (t[2] << 63), t[2] >> 1];
        assert_eq!(Goldilocks3Config::TRACE_MINUS_ONE_DIV_TWO, &half[..]);
        let z = Goldilocks3Config::QUADRATIC_NONRESIDUE_TO_T;
        assert_eq!(z, Goldilocks3::new(seven.pow(t), Goldilocks::zero(), Goldilocks::zero()));
        assert_eq!(z.pow([1u64 << 31]), -Goldilocks3::one(), "7^t has order 2^32");
        assert_eq!(<Goldilocks3 as ChallengeField>::FIELD_ID, 0x474C_0307);
        assert_eq!(<Goldilocks3 as ChallengeField>::DEGREE, 3);
    }

    #[test]
    fn goldilocks3_algebra_holds_on_random_values() {
        let mut rng = ark_std::test_rng();
        let x = Goldilocks3::new(Goldilocks::zero(), Goldilocks::one(), Goldilocks::zero());
        assert_eq!(x * x * x, Goldilocks3::from_base(b(7)), "X^3 = 7");
        for _ in 0..500 {
            let (a, c) = (Goldilocks3::rand(&mut rng), Goldilocks3::rand(&mut rng));
            assert_eq!(a * c, school(a, c), "Karatsuba = schoolbook");
            assert_eq!(a.square(), school(a, a));
            if !a.is_zero() {
                assert_eq!(a * a.inverse().unwrap(), Goldilocks3::one());
            }
            let mut f = a;
            f.frobenius_map_in_place(1);
            assert_eq!(f, a.pow([P]), "a^p by Frobenius");
            let s = a.square();
            let r = s.sqrt().expect("a square has a root");
            assert!(r == a || r == -a);
        }
        assert!(Goldilocks3::zero().inverse().is_none());
    }

    /// The port challenge takes every coordinate of 1 squeeze (k = 3) or of
    /// 2 base draws (k = 2); a challenge with a repeated coordinate fails here.
    #[test]
    fn the_port_challenge_uses_every_squeezed_coordinate() {
        use crate::transcript::Transcript;
        let (mut t, mut m) = (Transcript::new(b"gen-ch"), Transcript::new(b"gen-ch"));
        let c = super::challenge_goldilocks2(&mut t);
        #[cfg(feature = "field_k3")]
        let want = m.squeeze_coords::<Goldilocks>(3);
        #[cfg(not(feature = "field_k3"))]
        let want = vec![m.challenge_field_element::<Goldilocks>(), m.challenge_field_element()];
        assert_eq!(super::ext_coords(&c).to_vec(), want);
        assert_eq!(t.digest(), m.digest(), "same ratchets");
    }

    #[test]
    fn goldilocks3_le_bytes_are_canonical_and_refuse_bad_limbs() {
        let a = e([1, P - 1, 1u64 << 63]);
        let mut out = [0u8; 24];
        a.write_le(&mut out);
        assert_eq!(&out[0..8], &1u64.to_le_bytes());
        assert_eq!(&out[8..16], &(P - 1).to_le_bytes());
        assert_eq!(&out[16..24], &(1u64 << 63).to_le_bytes());
        assert_eq!(Goldilocks3::read_le(&out), Some(a));
        let mut bad = out;
        bad[16..24].copy_from_slice(&P.to_le_bytes());
        assert_eq!(Goldilocks3::read_le(&bad), None, "limb = p refused");
        assert_eq!(Goldilocks3::read_le(&out[..16]), None, "16 bytes refused");
        assert_eq!(Goldilocks3::from_coords(&a.coords()), Some(a));
        assert_eq!(Goldilocks3::from_coords(&a.coords()[..2]), None);
    }

    #[test]
    fn goldilocks3_matches_the_python_kat() {
        use sha2::{Digest, Sha256};
        let path = std::env::var("FASR_GL3_KAT").unwrap_or_else(|_| {
            concat!(env!("CARGO_MANIFEST_DIR"), "/src/kats_gl3_v13.txt").to_string()
        });
        let text = std::fs::read_to_string(&path).expect("KAT file");
        let sha: String = Sha256::digest(text.as_bytes()).iter().map(|x| format!("{x:02x}")).collect();
        assert_eq!(sha, KAT_SHA256, "KAT {path} is not the pinned file");
        let hdr: usize = text
            .lines()
            .find_map(|l| l.strip_prefix("# lines "))
            .and_then(|n| n.trim().parse().ok())
            .expect("header line count");
        let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex");
        let mut n = 0usize;
        for l in text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
            let (lhs, rhs) = l.split_once(" = ").expect("op = out");
            let mut it = lhs.split_whitespace();
            let op = it.next().unwrap();
            let args: Vec<&str> = it.collect();
            let ext = |i: usize| e([hex(args[i]), hex(args[i + 1]), hex(args[i + 2])]);
            let outs: Vec<&str> = rhs.split_whitespace().collect();
            if op == "le" {
                let mut buf = [0u8; 24];
                ext(0).write_le(&mut buf);
                let got: String = buf.iter().map(|x| format!("{x:02x}")).collect();
                assert_eq!(got, outs[0], "le line: {l}");
                n += 1;
                continue;
            }
            let want = [hex(outs[0]), hex(outs[1]), hex(outs[2])];
            let got = match op {
                "add" => ext(0) + ext(3),
                "sub" => ext(0) - ext(3),
                "neg" => -ext(0),
                "mul" => ext(0) * ext(3),
                "sqr" => ext(0).square(),
                "scale" => ext(0).mul_base(b(hex(args[3]))),
                "frob1" => {
                    let mut f = ext(0);
                    f.frobenius_map_in_place(1);
                    f
                }
                "frob2" => {
                    let mut f = ext(0);
                    f.frobenius_map_in_place(2);
                    f
                }
                "inv" => ext(0).inverse().expect("nonzero"),
                "dot" => {
                    let k: usize = args[0].parse().unwrap();
                    let (x, y) = (ext(1), ext(4));
                    (0..k).fold(Goldilocks3::zero(), |s, _| s + x * y)
                }
                _ => panic!("unknown op {op}"),
            };
            let c = got.coords();
            assert_eq!([canon(c[0]), canon(c[1]), canon(c[2])], want, "line: {l}");
            n += 1;
        }
        assert_eq!(n, hdr, "every KAT line checked");
        println!("GL3_KAT_PASS lines={n} sha={}", &sha[..16]);
    }

    /// Cross-check against lane E1's ext3 KAT (a separate author, generated
    /// from the recipe for the CUDA header). The file lives outside the crate:
    /// `FASR_E1_KAT3=<path> cargo test ... -- --ignored goldilocks3_matches_e1`.
    #[test]
    #[ignore = "needs FASR_E1_KAT3 (fasr-cuda tests/vectors/kat3_v2_seed1.txt)"]
    fn goldilocks3_matches_e1_kat3() {
        use sha2::{Digest, Sha256};
        const E1_SHA256: &str = "c538b8a8e7fd9b06c5ee8d5939fe2657618048014ca0a10532f8e66fcf3220c2";
        let path = std::env::var("FASR_E1_KAT3").expect("FASR_E1_KAT3");
        let text = std::fs::read_to_string(&path).expect("E1 KAT file");
        let sha: String = Sha256::digest(text.as_bytes()).iter().map(|x| format!("{x:02x}")).collect();
        assert_eq!(sha, E1_SHA256, "{path} is not the pinned E1 file");
        let hex = |s: &str| u64::from_str_radix(s, 16).expect("hex");
        let (mut n, mut skipped) = (0usize, 0usize);
        let mut ops = std::collections::BTreeMap::<String, usize>::new();
        for l in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
            let f: Vec<&str> = l.split_whitespace().collect();
            let v: Vec<u64> = f[1..].iter().map(|x| hex(x)).collect();
            let ext = |i: usize| e([v[i], v[i + 1], v[i + 2]]);
            let last3 = |w: &[u64]| [w[w.len() - 3], w[w.len() - 2], w[w.len() - 1]];
            let got = |x: Goldilocks3| {
                let c = x.coords();
                [canon(c[0]), canon(c[1]), canon(c[2])]
            };
            match f[0] {
                "e3add" => assert_eq!(got(ext(0) + ext(3)), last3(&v), "{l}"),
                "e3sub" => assert_eq!(got(ext(0) - ext(3)), last3(&v), "{l}"),
                "e3mul" => assert_eq!(got(ext(0) * ext(3)), last3(&v), "{l}"),
                "e3sqr" => assert_eq!(got(ext(0).square()), last3(&v), "{l}"),
                "e3neg" => assert_eq!(got(-ext(0)), last3(&v), "{l}"),
                "e3inv" => {
                    let r = ext(0).inverse().unwrap_or_else(Goldilocks3::zero);
                    assert_eq!(got(r), last3(&v), "{l}")
                }
                "e3scale" => assert_eq!(got(ext(0).mul_base(b(v[3]))), last3(&v), "{l}"),
                "e3frobj" => {
                    let mut x = ext(1);
                    x.frobenius_map_in_place(v[0] as usize);
                    assert_eq!(got(x), last3(&v), "{l}")
                }
                "e3red" => {
                    let two64 = b(u32::MAX as u64) * b(1u64 << 32) + b(u32::MAX as u64) + b(1);
                    let r = b(v[0]) + b(v[1]) * two64 + b(v[2]) * two64 * two64;
                    assert_eq!(canon(r), v[3], "{l}")
                }
                // Integer internals of the CUDA lazy accumulator: no Rust twin.
                "e3u192add" | "e3u192sub" | "e3u192ap" => {
                    skipped += 1;
                    continue;
                }
                "e3frob1" | "e3frob2" => {
                    let mut x = ext(0);
                    x.frobenius_map_in_place(if f[0] == "e3frob1" { 1 } else { 2 });
                    assert_eq!(got(x), last3(&v), "{l}")
                }
                "e3canon" => assert_eq!(got(ext(0)), last3(&v), "{l}"),
                "e3isc" => {
                    let mut buf = [0u8; 24];
                    for i in 0..3 {
                        buf[8 * i..8 * i + 8].copy_from_slice(&v[i].to_le_bytes());
                    }
                    assert_eq!(Goldilocks3::read_le(&buf).is_some(), v[3] == 1, "{l}")
                }
                "e3dot" => {
                    let k = v[0] as usize;
                    assert_eq!(v.len(), 1 + 6 * k + 3, "{l}");
                    let s = (0..k).fold(Goldilocks3::zero(), |s, i| s + ext(1 + 6 * i) * ext(4 + 6 * i));
                    assert_eq!(got(s), last3(&v), "dot n={k}")
                }
                op => panic!("unknown E1 op {op}"),
            }
            *ops.entry(f[0].to_string()).or_default() += 1;
            n += 1;
        }
        assert!(n > 40_000, "E1 file too short: {n}");
        println!("GL3_E1_KAT_PASS lines={n} skipped_u192={skipped} sha={} ops={ops:?}", &sha[..16]);
    }
}

/// `a * b` in GF(p^3): schoolbook over 3 wide sums and 3 Montgomery
/// reductions (`7*b1`, `7*b2` folded in first). Equals `a * b` bit for bit.
#[inline(always)]
pub fn mul3_lazy(a: &Goldilocks3, b: &Goldilocks3) -> Goldilocks3 {
    let (a0, a1, a2) = (a.c0.0 .0[0] as u128, a.c1.0 .0[0] as u128, a.c2.0 .0[0] as u128);
    let (b0, b1, b2) = (b.c0.0 .0[0] as u128, b.c1.0 .0[0] as u128, b.c2.0 .0[0] as u128);
    let (w1, w2) = (mul7(b1 as u64) as u128, mul7(b2 as u64) as u128);
    let dot = |x: [u128; 3], y: [u128; 3]| -> u64 {
        let (l0, c0) = (x[0] * y[0]).overflowing_add(x[1] * y[1]);
        let (l1, c1) = l0.overflowing_add(x[2] * y[2]);
        redc(l1, c0 as u64 + c1 as u64)
    };
    let r0 = dot([a0, a1, a2], [b0, w2, w1]);
    let r1 = dot([a0, a1, a2], [b1, b0, w2]);
    let r2 = dot([a0, a1, a2], [b2, b1, b0]);
    Goldilocks3::new(
        Fp::new_unchecked(BigInt([r0])),
        Fp::new_unchecked(BigInt([r1])),
        Fp::new_unchecked(BigInt([r2])),
    )
}

/// `Goldilocks::from(v)` with 1 Montgomery product (`R^2 = p - 2^32`) for `v < p`.
#[inline(always)]
pub fn from_canon(v: u64) -> Goldilocks {
    if v < P {
        Fp::new_unchecked(BigInt([mont_mul(v, P - (1u64 << 32))]))
    } else {
        Goldilocks::from(v)
    }
}

/// [`from_canon`] for `v < 2^32`: the Montgomery form `v * 2^64 mod p` is `v * (2^32 - 1)` (`2^64 = 2^32 - 1 mod p`),
/// `= (v << 32) - v`, which is below `p` for every `v < 2^32` (no reduction; `from_canon_u32_matches_from_canon`).
#[inline(always)]
pub fn from_canon_u32(v: u32) -> Goldilocks {
    let v = v as u64;
    Fp::new_unchecked(BigInt([(v << 32) - v]))
}

/// `sum e[i] * y[i]` in GF(p^3) from the raw limbs by coordinate, `y[i] < 2^Y_BITS`.
#[inline]
pub fn dot3_soa(e0: &[u64], e1: &[u64], e2: &[u64], y: crate::simd_dot::Checked<'_>) -> Goldilocks3 {
    let a = crate::simd_dot::dot_u32([e0, e1, e2], y);
    Goldilocks3::new(from_canon(redc(a[0], 0)), from_canon(redc(a[1], 0)), from_canon(redc(a[2], 0)))
}

/// As [`dot3_soa`] for GF(p^2).
#[inline]
pub fn dot2_soa(e0: &[u64], e1: &[u64], y: crate::simd_dot::Checked<'_>) -> Goldilocks2 {
    let a = crate::simd_dot::dot_u32([e0, e1], y);
    Goldilocks2::new(from_canon(redc(a[0], 0)), from_canon(redc(a[1], 0)))
}

/// `x = l + h * 2^64` reduced as `x / 2^64 mod p` (see `redc`).
// Sums of 64-bit product halves: h < n * 2^64, so n < 2^62 terms (callers: 2^30).
#[inline(always)]
fn redc_split(l: u128, h: u128) -> u64 {
    let (lo, cy) = l.overflowing_add(h << 64);
    redc(lo, (h >> 64) as u64 + cy as u64)
}

/// `sum e[i] * t[i]` in GF(p^3) for a base slice: wide sums, 1 reduction per limb.
// Raw words < 2^64: each product splits into 2 u64 halves summed in u128.
#[inline]
pub fn dot3_base(e: &[Goldilocks3], t: &[Goldilocks]) -> Goldilocks3 {
    let (mut l, mut h) = ([0u128; 3], [0u128; 3]);
    for (x, y) in e.iter().zip(t) {
        let y = y.0 .0[0] as u128;
        let c = [x.c0.0 .0[0], x.c1.0 .0[0], x.c2.0 .0[0]];
        for d in 0..3 {
            let p = c[d] as u128 * y;
            l[d] += (p as u64) as u128;
            h[d] += p >> 64;
        }
    }
    let f = |d: usize| Fp::new_unchecked(BigInt([redc_split(l[d], h[d])]));
    Goldilocks3::new(f(0), f(1), f(2))
}

/// As [`dot3_base`] for GF(p^2).
#[inline]
pub fn dot2_base(e: &[Goldilocks2], t: &[Goldilocks]) -> Goldilocks2 {
    let (mut l, mut h) = ([0u128; 2], [0u128; 2]);
    for (x, y) in e.iter().zip(t) {
        let y = y.0 .0[0] as u128;
        let c = [x.c0.0 .0[0], x.c1.0 .0[0]];
        for d in 0..2 {
            let p = c[d] as u128 * y;
            l[d] += (p as u64) as u128;
            h[d] += p >> 64;
        }
    }
    let f = |d: usize| Fp::new_unchecked(BigInt([redc_split(l[d], h[d])]));
    Goldilocks2::new(f(0), f(1))
}

/// Public tables C and S as raw words, with their transposes (rows h, width lo).
struct Transposed {
    h: usize,
    lo: usize,
    c: Vec<u64>,
    s: Vec<u64>,
    kind: Kind,
    /// The [`RopeScope`] id for which `c` and `s` were last compared equal to the pinned tables (or built from them).
    pin: Option<u64>,
}

enum Kind {
    /// Raw words transposed.
    Words { ct: Vec<u64>, st: Vec<u64> },
    /// Every entry is `(y - off) * 2^-f` with `y < 2^Y_BITS`; `y` transposed.
    Scaled { ct: crate::simd_dot::SmallWords, st: crate::simd_dot::SmallWords, off: u32, inv_scale: Goldilocks },
}

fn transpose<T: Copy + Default>(t: &[T], h: usize, lo: usize) -> Vec<T> {
    const TW: usize = 16;
    let mut o = vec![T::default(); h * lo];
    let mut l0 = 0;
    while l0 < lo {
        let w = TW.min(lo - l0);
        for r in 0..h {
            for (j, v) in t[r * lo + l0..r * lo + l0 + w].iter().enumerate() {
                o[(l0 + j) * h + r] = *v;
            }
        }
        l0 += w;
    }
    o
}

/// The centred integer `v * 2^f mod p`.
fn scaled_centred(v: u64, k: u64) -> i64 {
    let r = (v as u128 * k as u128 % P as u128) as u64;
    if r > P / 2 { -((P - r) as i64) } else { r as i64 }
}

/// The least `f <= 40` with every canonical entry `v * 2^f` a centred integer
/// below `2^23` in magnitude; sampled first, then checked on all entries.
fn find_scale(words: &[&[u64]]) -> Option<u32> {
    const LIM: i64 = 1 << 23;
    let canon = |w: &u64| redc(*w as u128, 0);
    let n: usize = words.iter().map(|w| w.len()).sum();
    if n == 0 {
        return None;
    }
    let step = (n / 64).max(1);
    for f in 0..=40u32 {
        let k = ((1u128 << f) % P as u128) as u64;
        let sample_ok = words.iter().flat_map(|w| w.iter()).step_by(step).all(|w| scaled_centred(canon(w), k).abs() < LIM);
        if sample_ok && words.iter().all(|w| w.iter().all(|x| scaled_centred(canon(x), k).abs() < LIM)) {
            return Some(f);
        }
    }
    None
}

fn build_transposed(cw: Vec<u64>, sw: Vec<u64>, h: usize, lo: usize) -> Transposed {
    use ark_ff::Field;
    let scaled = find_scale(&[&cw, &sw]).and_then(|f| {
        let k = ((1u128 << f) % P as u128) as u64;
        let off = 1u32 << 23;
        let y = |w: &Vec<u64>| {
            let v: Vec<u32> = w.iter().map(|x| (scaled_centred(redc(*x as u128, 0), k) + off as i64) as u32).collect();
            crate::simd_dot::SmallWords::new(transpose(&v, h, lo).into())
        };
        let inv_scale = from_canon(k).inverse().expect("2^f is nonzero");
        Some(Kind::Scaled { ct: y(&cw)?, st: y(&sw)?, off, inv_scale })
    });
    let kind = scaled.unwrap_or_else(|| Kind::Words { ct: transpose(&cw, h, lo), st: transpose(&sw, h, lo) });
    Transposed { h, lo, c: cw, s: sw, kind, pin: None }
}

/// Test builds: how many times the word-by-word compare of a cached transpose ran on this thread.
#[cfg(test)]
thread_local! {
    static ROPE_COMPARES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

thread_local! {
    static ROPE_T: core::cell::RefCell<Option<Transposed>> = const { core::cell::RefCell::new(None) };
    static ROPE_PIN: core::cell::Cell<Option<RopePin>> = const { core::cell::Cell::new(None) };
}

/// The 2 public tables a [`RopeScope`] holds borrowed: address and length of each, and the scope id.
#[derive(Clone, Copy)]
struct RopePin {
    c: (usize, usize),
    s: (usize, usize),
    id: u64,
}

/// Holds the 2 public rope tables BORROWED (so no code can change their words) for the life of the guard.
/// Inside it, a [`rope_contract`] call on exactly these 2 slices (same address and length) skips the word-by-word
/// compare of the cached transposes once the cache has been compared equal inside this scope: the words cannot have
/// changed since, because the guard holds the borrow. A call on any other slice, a call outside the scope, a call in a
/// later scope, and a cache that was rebuilt for other words all take the full compare as before. Same sums, same
/// refusals; only the repeated compare of an unchanged table is skipped. Per thread.
#[must_use = "the guard holds the borrow; dropping it at once ends the scope"]
pub struct RopeScope<'a> {
    prev: Option<RopePin>,
    id: u64,
    _tables: core::marker::PhantomData<(&'a [Goldilocks], &'a [Goldilocks])>,
}

/// Open a [`RopeScope`] over the public tables `c` and `s` (scope ends when the guard drops).
pub fn rope_scope<'a>(c: &'a [Goldilocks], s: &'a [Goldilocks]) -> RopeScope<'a> {
    static NEXT_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
    let id = NEXT_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let pin = RopePin { c: (c.as_ptr() as usize, c.len()), s: (s.as_ptr() as usize, s.len()), id };
    let prev = ROPE_PIN.with(|p| p.replace(Some(pin)));
    RopeScope { prev, id, _tables: core::marker::PhantomData }
}

/// Fail closed on a scope that ends out of order: the pin and the cache pin of this scope are cleared whatever
/// happens, so no later call can skip a compare on a dead scope id, and then a scope that was not the innermost
/// one panics (never while another panic unwinds). A guard that is leaked (`mem::forget`) cannot be seen here: the
/// `tcb_scan` pin allows exactly 1 production call, bound by name (`rope_scope_has_one_production_caller`).
impl Drop for RopeScope<'_> {
    fn drop(&mut self) {
        let id = self.id;
        let lifo = ROPE_PIN
            .try_with(|p| {
                let ok = p.get().map(|x| x.id) == Some(id);
                p.set(if ok { self.prev } else { None });
                ok
            })
            .unwrap_or(false);
        let cleared = ROPE_T
            .try_with(|t| match t.try_borrow_mut() {
                Ok(mut g) => {
                    if let Some(x) = g.as_mut() {
                        if x.pin == Some(id) {
                            x.pin = None;
                        }
                    }
                    true
                }
                Err(_) => false,
            })
            .unwrap_or(true);
        if !(lifo && cleared) && !std::thread::panicking() {
            panic!("RopeScope {id} dropped out of order (innermost open scope: {lifo}, cache pin cleared: {cleared}): pins cleared");
        }
    }
}

/// `(sum_h a[h] c[h*lo+l], sum_h a[h] s[h*lo+l])` for each `l < lo`, in [`Ext`].
// Scaled tables: exact u128 sums of 64-bit limbs times y < 2^24 (simd_dot).
// Else product halves summed apart in u128 (rows < 2^62, redc_split).
// The transposes are reused only while the raw words equal c and s exactly.
pub fn rope_contract(a: &[Ext], c: &[Goldilocks], s: &[Goldilocks], lo: usize) -> Result<(Vec<Ext>, Vec<Ext>), &'static str> {
    use ark_ff::Field;
    let h = a.len();
    let zero = ext_from_coords([Fp::new_unchecked(BigInt([0])); EXT_DEGREE]);
    let (mut ra, mut rb) = (vec![zero; lo], vec![zero; lo]);
    if h.checked_mul(lo) != Some(c.len()) || c.len() != s.len() {
        return Err("RopeContractShape");
    }
    let acol: [Vec<u64>; EXT_DEGREE] = core::array::from_fn(|d| a.iter().map(|x| ext_coords(x)[d].0 .0[0]).collect());
    let acol: [&[u64]; EXT_DEGREE] = core::array::from_fn(|d| &acol[d][..h]);
    let a_sum = a.iter().fold(zero, |x, y| x + *y);
    // One output cell per `l`, independent of every other: a pool of 1 thread runs the plain loop (the 1-core form),
    // a larger pool runs the same cells in chunks (same values, no shared state).
    fn each<F: Fn(usize) -> Ext + Sync>(out: &mut [Ext], cell: F) {
        if rayon::current_num_threads() > 1 && out.len() >= 64 {
            use rayon::prelude::*;
            out.par_iter_mut().enumerate().with_min_len(16).for_each(|(l, o)| *o = cell(l));
        } else {
            for (l, o) in out.iter_mut().enumerate() {
                *o = cell(l);
            }
        }
    }
    let words = |t: &[u64], out: &mut [Ext]| {
        each(out, |l| {
            let col = &t[l * h..(l + 1) * h];
            let (mut lw, mut hw) = ([0u128; EXT_DEGREE], [0u128; EXT_DEGREE]);
            for r in 0..h {
                let y = col[r] as u128;
                for d in 0..EXT_DEGREE {
                    let p = acol[d][r] as u128 * y;
                    lw[d] += (p as u64) as u128;
                    hw[d] += p >> 64;
                }
            }
            ext_from_coords(core::array::from_fn(|d| Fp::new_unchecked(BigInt([redc_split(lw[d], hw[d])]))))
        });
    };
    let scaled = |t: &crate::simd_dot::SmallWords, out: &mut [Ext], off: u32, inv_scale: Goldilocks| {
        let fix = a_sum * lift(from_canon(off as u64));
        each(out, |l| {
            let sums = crate::simd_dot::dot_u32(acol, t.all().slice(l * h..(l + 1) * h));
            let x = ext_from_coords(core::array::from_fn(|d| from_canon(redc(sums[d], 0))));
            (x - fix).mul_by_base_prime_field(&inv_scale)
        });
    };
    ROPE_T.with(|cell| {
        let mut g = cell.borrow_mut();
        // exact equality; the OR-fold vectorizes, the early exit is per 4096 words
        // a pool of 1 thread compares chunk by chunk; a larger pool compares the same chunks in parallel (same verdict)
        let same = |w: &[u64], t: &[Goldilocks]| {
            #[cfg(test)]
            ROPE_COMPARES.with(|n| n.set(n.get() + 1));
            let eq = |(a, b): (&[u64], &[Goldilocks])| a.iter().zip(b).fold(0u64, |d, (x, y)| d | (x ^ y.0 .0[0])) == 0;
            w.len() == t.len()
                && if rayon::current_num_threads() > 1 && w.len() >= 1 << 16 {
                    use rayon::prelude::*;
                    w.par_chunks(4096).zip(t.par_chunks(4096)).all(eq)
                } else {
                    w.chunks(4096).zip(t.chunks(4096)).all(eq)
                }
        };
        // The id of the open scope whose pinned tables are exactly `c` and `s` (same address and length), if any.
        let pin = ROPE_PIN
            .with(|p| p.get())
            .filter(|p| p.c == (c.as_ptr() as usize, c.len()) && p.s == (s.as_ptr() as usize, s.len()))
            .map(|p| p.id);
        let hit = matches!(&*g, Some(x) if x.h == h && x.lo == lo
            && ((pin.is_some() && x.pin == pin) || (same(&x.c, c) && same(&x.s, s))));
        if !hit {
            let (cw, sw): (Vec<u64>, Vec<u64>) = (c.iter().map(|v| v.0 .0[0]).collect(), s.iter().map(|v| v.0 .0[0]).collect());
            *g = Some(build_transposed(cw, sw, h, lo));
        }
        // equal to the pinned tables now (compared or just built): later calls of this scope may skip the compare
        g.as_mut().expect("set above").pin = pin;
        let x = g.as_ref().expect("set above");
        match &x.kind {
            Kind::Scaled { ct, st, off, inv_scale } => {
                scaled(ct, &mut ra, *off, *inv_scale);
                scaled(st, &mut rb, *off, *inv_scale);
            }
            Kind::Words { ct, st } => {
                words(ct, &mut ra);
                words(st, &mut rb);
            }
        }
    });
    Ok((ra, rb))
}

/// `a * b` in [`Ext`]: the lazy GF(p^3) product under `field_k3`.
#[inline(always)]
pub fn ext_mul(a: &Ext, b: &Ext) -> Ext {
    #[cfg(feature = "field_k3")]
    return mul3_lazy(a, b);
    #[cfg(not(feature = "field_k3"))]
    return *a * *b;
}

/// `a * b` for a base element `b`: 3 reductions under `field_k3`.
#[inline(always)]
pub fn ext_mul_base(a: &Ext, b: &Goldilocks) -> Ext {
    #[cfg(feature = "field_k3")]
    {
        let y = b.0 .0[0] as u128;
        let f = |c: &Goldilocks| Fp::new_unchecked(BigInt([redc(c.0 .0[0] as u128 * y, 0)]));
        return Goldilocks3::new(f(&a.c0), f(&a.c1), f(&a.c2));
    }
    #[cfg(not(feature = "field_k3"))]
    return *a * lift(*b);
}

/// KATs: the hand-written Goldilocks arithmetic equals the arkworks-derived
/// generic Montgomery arithmetic on raw Montgomery limbs.
#[cfg(test)]
mod hand_field_tests {
    use super::*;
    use ark_ff::{AdditiveGroup, Field, PrimeField, Zero};
    use ark_std::rand::{Rng, SeedableRng};

    struct Ref3;
    impl Fp3Config for Ref3 {
        type Fp = GoldilocksArk;
        const NONRESIDUE: GoldilocksArk = MontFp!("7");
        const FROBENIUS_COEFF_FP3_C1: &'static [GoldilocksArk] = &[MontFp!("1")];
        const FROBENIUS_COEFF_FP3_C2: &'static [GoldilocksArk] = &[MontFp!("1")];
        const TWO_ADICITY: u32 = 32;
        const TRACE_MINUS_ONE_DIV_TWO: &'static [u64] = &[0];
        const QUADRATIC_NONRESIDUE_TO_T: Fp3<Self> =
            Fp3::<Self>::new(MontFp!("1"), MontFp!("0"), MontFp!("0"));
    }
    type R3 = Fp3<Ref3>;

    const EDGE: [u64; 14] = [
        0, 1, 2, 7, 0xFFFF_FFFF, 0x1_0000_0000, 0x1_0000_0001, P - 1, P - 2, P - 0xFFFF_FFFF,
        P / 2, P / 2 + 1, 0x8000_0000_0000_0000, 0xFFFF_FFFE_0000_0000,
    ];

    fn raw(x: u64) -> (Goldilocks, GoldilocksArk) {
        (Fp::new_unchecked(BigInt([x])), Fp::new_unchecked(BigInt([x])))
    }
    fn same(a: Goldilocks, b: GoldilocksArk) -> bool {
        a.0 .0[0] == b.0 .0[0] && a.0 .0[0] < P
    }
    fn pair3(c: [u64; 3]) -> (Goldilocks3, R3) {
        let (a0, r0) = raw(c[0]);
        let (a1, r1) = raw(c[1]);
        let (a2, r2) = raw(c[2]);
        (Goldilocks3::new(a0, a1, a2), R3::new(r0, r1, r2))
    }
    fn same3(a: Goldilocks3, b: R3) -> bool {
        same(a.c0, b.c0) && same(a.c1, b.c1) && same(a.c2, b.c2)
    }
    fn operand(rng: &mut impl Rng) -> u64 {
        match rng.gen_range(0..8u32) {
            0 => EDGE[rng.gen_range(0..EDGE.len())],
            1 => P - 1 - rng.gen_range(0..4u64),
            2 => rng.gen_range(0..4u64),
            _ => rng.gen_range(0..P),
        }
    }

    #[test]
    fn base_ops_match_ark_exhaustive_edges_and_random() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C31);
        let mut vals: Vec<u64> = EDGE.to_vec();
        for _ in 0..200 {
            vals.push(operand(&mut rng));
        }
        for &x in &vals {
            for &y in &vals {
                let ((a, ra), (b, rb)) = (raw(x), raw(y));
                assert!(same(a * b, ra * rb), "mul {x} {y}");
                assert!(same(a + b, ra + rb), "add {x} {y}");
                assert!(same(a - b, ra - rb), "sub {x} {y}");
            }
            let (a, ra) = raw(x);
            assert!(same(a.square(), ra.square()), "sq {x}");
            assert!(same(-a, -ra), "neg {x}");
            assert!(same(a.double(), ra.double()), "dbl {x}");
            assert_eq!(a.into_bigint().0[0], ra.into_bigint().0[0], "into {x}");
            assert!(same(a * Goldilocks::from(7u64), ra * GoldilocksArk::from(7u64)));
            assert!(same({ let mut t = a; Goldilocks3Config::mul_fp_by_nonresidue_in_place(&mut t); t },
                         ra * GoldilocksArk::from(7u64)), "mul7 {x}");
            assert_eq!(a.inverse().map(|i| i.0 .0[0]), ra.inverse().map(|i| i.0 .0[0]));
        }
        assert_eq!(Goldilocks::from(0x1234_5678_9abc_def0u64).0 .0[0],
                   GoldilocksArk::from(0x1234_5678_9abc_def0u64).0 .0[0]);
    }

    #[test]
    fn ext3_mul_square_inverse_match_ark_1e6() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C33);
        for i in 0..1_000_000u32 {
            let c = [operand(&mut rng), operand(&mut rng), operand(&mut rng)];
            let d = [operand(&mut rng), operand(&mut rng), operand(&mut rng)];
            let ((a, ra), (b, rb)) = (pair3(c), pair3(d));
            assert!(same3(a * b, ra * rb), "mul {i} {c:?} {d:?}");
            if i % 8 == 0 {
                assert!(same3(a.square(), ra.square()), "sq {i} {c:?}");
                assert!(same3(a + b, ra + rb) && same3(a - b, ra - rb) && same3(-a, -ra));
            }
            if i % 64 == 0 {
                match (a.inverse(), ra.inverse()) {
                    (Some(x), Some(y)) => assert!(same3(x, y), "inv {c:?}"),
                    (None, None) => {}
                    _ => panic!("inverse presence {c:?}"),
                }
            }
        }
        for &x in &EDGE {
            for &y in &EDGE {
                for &z in &EDGE {
                    let ((a, ra), (b, rb)) = (pair3([x, y, z]), pair3([z, x, y]));
                    assert!(same3(a * b, ra * rb));
                    assert!(same3(a.square(), ra.square()));
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_ext3_mul() {
        use std::hint::black_box;
        use std::time::Instant;
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(5);
        let n = 4096usize;
        let c: Vec<[u64; 3]> = (0..n).map(|_| [rng.gen_range(0..P), rng.gen_range(0..P), rng.gen_range(0..P)]).collect();
        let new: Vec<Goldilocks3> = c.iter().map(|&c| pair3(c).0).collect();
        let old: Vec<R3> = c.iter().map(|&c| pair3(c).1).collect();
        let iters = 20_000usize;
        // dependent chain (latency) and independent products (throughput)
        let t = Instant::now();
        let mut x = old[0];
        for i in 0..iters * 64 { x *= old[i & (n - 1)]; }
        let t_old_chain = t.elapsed().as_secs_f64() * 1e9 / (iters * 64) as f64;
        black_box(x);
        let t = Instant::now();
        let mut x = new[0];
        for i in 0..iters * 64 { x *= new[i & (n - 1)]; }
        let t_new_chain = t.elapsed().as_secs_f64() * 1e9 / (iters * 64) as f64;
        black_box(x);
        let t = Instant::now();
        let mut x = new[0];
        for i in 0..iters * 64 { x = mul3_lazy(&x, &new[i & (n - 1)]); }
        let t_lazy_chain = t.elapsed().as_secs_f64() * 1e9 / (iters * 64) as f64;
        black_box(x);
        let mut acc = R3::zero();
        let t = Instant::now();
        for _ in 0..iters / 4 { for i in 0..n { acc += old[i] * old[(i * 7 + 1) & (n - 1)]; } }
        let t_old_tp = t.elapsed().as_secs_f64() * 1e9 / (iters / 4 * n) as f64;
        black_box(acc);
        let mut acc = Goldilocks3::zero();
        let t = Instant::now();
        for _ in 0..iters / 4 { for i in 0..n { acc += new[i] * new[(i * 7 + 1) & (n - 1)]; } }
        let t_new_tp = t.elapsed().as_secs_f64() * 1e9 / (iters / 4 * n) as f64;
        black_box(acc);
        let mut acc = Goldilocks3::zero();
        let t = Instant::now();
        for _ in 0..iters / 4 { for i in 0..n { acc += mul3_lazy(&new[i], &new[(i * 7 + 1) & (n - 1)]); } }
        let t_lazy_tp = t.elapsed().as_secs_f64() * 1e9 / (iters / 4 * n) as f64;
        black_box(acc);
        let t = Instant::now();
        let mut x = old[0];
        for i in 0..iters * 8 { x = x.inverse().unwrap() + old[i & (n - 1)]; }
        let t_old_inv = t.elapsed().as_secs_f64() * 1e9 / (iters * 8) as f64;
        black_box(x);
        let t = Instant::now();
        let mut x = new[0];
        for i in 0..iters * 8 { x = x.inverse().unwrap() + new[i & (n - 1)]; }
        let t_new_inv = t.elapsed().as_secs_f64() * 1e9 / (iters * 8) as f64;
        black_box(x);
        println!("BENCH ext3 mul ns: chain ark {t_old_chain:.2} hand {t_new_chain:.2} lazy {t_lazy_chain:.2} | tput ark {t_old_tp:.2} hand {t_new_tp:.2} lazy {t_lazy_tp:.2} | inverse ark {t_old_inv:.1} hand {t_new_inv:.1}");
    }

    /// Every (a, b) over the boundary operands (14^3 per side, 14^6 pairs) against the arkworks-derived product.
    #[test]
    fn mul3_lazy_boundary_pairs_exhaustive() {
        let all: Vec<(Goldilocks3, R3)> =
            EDGE.iter().flat_map(|&x| EDGE.iter().flat_map(move |&y| EDGE.iter().map(move |&z| pair3([x, y, z])))).collect();
        assert_eq!(all.len(), 14 * 14 * 14);
        let mut n = 0u64;
        for (a, ra) in &all {
            for (b, rb) in &all {
                assert!(same3(mul3_lazy(a, b), *ra * *rb));
                n += 1;
            }
        }
        assert_eq!(n, 14u64.pow(6));
    }

    /// `eq_eval` and `eq_weights` over GF(p^3) (lazy product) equal the plain `*` forms, serial and parallel arms.
    #[test]
    fn eq_eval_and_eq_weights_k3_equal_the_plain_product() {
        use ark_ff::{Field, UniformRand};
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C43);
        for n in [0usize, 1, 2, 5, 11, 12, 13, 15] {
            let a: Vec<Goldilocks3> = (0..n).map(|_| Goldilocks3::rand(&mut rng)).collect();
            let b: Vec<Goldilocks3> = (0..n).map(|_| Goldilocks3::rand(&mut rng)).collect();
            let want = a.iter().zip(&b).fold(Goldilocks3::ONE, |acc, (&x, &y)| {
                acc * (x * y + (Goldilocks3::ONE - x) * (Goldilocks3::ONE - y))
            });
            assert_eq!(eq_eval(&a, &b), want, "eq_eval n={n}");
            assert_eq!(eq_weights(&a), eq_weights_serial(&a), "eq_weights n={n}");
        }
        // boundary coordinates
        let z: Vec<Goldilocks3> = EDGE.iter().map(|&e| pair3([e, 1, P - 1]).0).collect();
        assert_eq!(eq_weights(&z[..12]), eq_weights_serial(&z[..12]));
        assert_eq!(eq_eval(&z, &z.iter().rev().copied().collect::<Vec<_>>()), {
            let r: Vec<Goldilocks3> = z.iter().rev().copied().collect();
            z.iter().zip(&r).fold(Goldilocks3::ONE, |acc, (&x, &y)| {
                acc * (x * y + (Goldilocks3::ONE - x) * (Goldilocks3::ONE - y))
            })
        });
    }

    #[test]
    fn hand_inverse_matches_ark() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C61);
        let mut vs: Vec<u64> = EDGE.to_vec();
        vs.extend((1..5000u64).map(|i| i));
        vs.extend((1..5000u64).map(|i| P - i));
        vs.extend((0..300_000u32).map(|_| operand(&mut rng)));
        for v in vs {
            let (h, r) = raw(v);
            match (h.inverse(), r.inverse()) {
                (None, None) => assert_eq!(v, 0),
                (Some(a), Some(b)) => {
                    assert_eq!(a.0 .0[0], b.0 .0[0], "{v}");
                    assert_eq!(a * h, Goldilocks::from(1u64));
                }
                _ => panic!("inverse presence {v}"),
            }
        }
        assert!(Goldilocks::from(0u64).inverse().is_none());
    }

    #[test]
    fn from_canon_u32_matches_from_canon() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C41);
        let mut vs: Vec<u32> = vec![0, 1, 2, 3, 255, 256, 65535, 65536, 1 << 31, (1 << 31) + 1, u32::MAX - 1, u32::MAX];
        vs.extend((0..32u32).map(|k| 1u32 << k));
        vs.extend((0..2_000_000u32).map(|_| rng.r#gen::<u32>()));
        vs.extend(0..70_000u32);
        for v in vs {
            let (a, b) = (from_canon_u32(v), from_canon(v as u64));
            assert_eq!(a.0 .0[0], b.0 .0[0], "{v}");
            assert_eq!(a.into_bigint().0[0], v as u64, "{v}");
        }
    }

    #[test]
    fn mul3_lazy_matches_ark() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C35);
        for _ in 0..1_000_000u32 {
            let c = [operand(&mut rng), operand(&mut rng), operand(&mut rng)];
            let d = [operand(&mut rng), operand(&mut rng), operand(&mut rng)];
            let ((a, ra), (b, rb)) = (pair3(c), pair3(d));
            assert!(same3(mul3_lazy(&a, &b), ra * rb), "{c:?} {d:?}");
        }
        for &x in &EDGE { for &y in &EDGE { for &z in &EDGE {
            let ((a, ra), (b, rb)) = (pair3([x, y, z]), pair3([z, y, x]));
            assert!(same3(mul3_lazy(&a, &b), ra * rb));
            assert!(same3(mul3_lazy(&a, &a), ra * ra));
        }}}
    }

    #[test]
    fn ext_mul_base_and_folds_match_ark() {
        if !cfg!(feature = "field_k3") {
            return;
        }
        ext_mul_base_and_folds_k3();
    }

    #[cfg(not(feature = "field_k3"))]
    fn ext_mul_base_and_folds_k3() {}

    #[cfg(feature = "field_k3")]
    fn ext_mul_base_and_folds_k3() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C37);
        for _ in 0..1_000_000u32 {
            let c = [operand(&mut rng), operand(&mut rng), operand(&mut rng)];
            let y = operand(&mut rng);
            let ((a, ra), (b, rb)) = (pair3(c), raw(y));
            let got = ext_mul_base(&a, &b);
            let want = ra * R3::new(rb, GoldilocksArk::zero(), GoldilocksArk::zero());
            assert!(same3(got, want), "{c:?} {y}");
        }
        let (e, re): (Vec<Goldilocks3>, Vec<R3>) = (0..64)
            .map(|_| pair3([operand(&mut rng), operand(&mut rng), operand(&mut rng)]))
            .unzip();
        let (r, rr) = pair3([operand(&mut rng), operand(&mut rng), operand(&mut rng)]);
        let got = crate::sumcheck_ext::fold_ext(&e, r);
        for k in 0..32 {
            let want = re[2 * k] + rr * (re[2 * k + 1] - re[2 * k]);
            assert!(same3(got[k], want), "fold_ext {k}");
        }
        let base: Vec<u64> = (0..64).map(|_| operand(&mut rng)).collect();
        let got = crate::sumcheck_ext::fold_base_by_ext_from(
            64, |i| Fp::new_unchecked(BigInt([base[i]])), r);
        for k in 0..32 {
            let (a, b) = (raw(base[2 * k]).1, raw(base[2 * k + 1]).1);
            let la = R3::new(a, GoldilocksArk::zero(), GoldilocksArk::zero());
            let lb = R3::new(b, GoldilocksArk::zero(), GoldilocksArk::zero());
            assert!(same3(got[k], la + rr * (lb - la)), "fold_base {k}");
        }
    }
}

#[cfg(test)]
mod dot3_bench {
    use super::*;

    // variant: low and high product halves summed apart (no carry bit)
    fn v1(e: &[Goldilocks3], t: &[Goldilocks]) -> Goldilocks3 {
        let (mut l, mut h) = ([0u128; 3], [0u128; 3]);
        for (x, y) in e.iter().zip(t) {
            let y = y.0 .0[0] as u128;
            let c = [x.c0.0 .0[0], x.c1.0 .0[0], x.c2.0 .0[0]];
            for d in 0..3 {
                let p = c[d] as u128 * y;
                l[d] += (p as u64) as u128;
                h[d] += p >> 64;
            }
        }
        let f = |d: usize| {
            let (lo, cy) = l[d].overflowing_add(h[d] << 64);
            Fp::new_unchecked(BigInt([redc(lo, (h[d] >> 64) as u64 + cy as u64)]))
        };
        Goldilocks3::new(f(0), f(1), f(2))
    }

    // variant: 4 entries per step, 2 accumulators sets
    fn v2(e: &[Goldilocks3], t: &[Goldilocks]) -> Goldilocks3 {
        let mut acc = [[0u128; 3]; 2];
        let mut cnt = [[0u64; 3]; 2];
        for (xs, ys) in e.chunks_exact(2).zip(t.chunks_exact(2)) {
            for k in 0..2 {
                let y = ys[k].0 .0[0] as u128;
                let c = [xs[k].c0.0 .0[0], xs[k].c1.0 .0[0], xs[k].c2.0 .0[0]];
                for d in 0..3 {
                    let (v, cy) = acc[k][d].overflowing_add(c[d] as u128 * y);
                    acc[k][d] = v;
                    cnt[k][d] += cy as u64;
                }
            }
        }
        let f = |d: usize| {
            let (lo, cy) = acc[0][d].overflowing_add(acc[1][d]);
            // 2 sums, each < 2^128 + cnt: redc takes hi < 2^62
            Fp::new_unchecked(BigInt([redc(lo, cnt[0][d] + cnt[1][d] + cy as u64)]))
        };
        Goldilocks3::new(f(0), f(1), f(2))
    }

    #[test]
    #[ignore = "timing only"]
    fn bench_dot3() {
        let n = 1usize << 12;
        let reps = 8192usize;
        let mut x = 0x1234_5678u64;
        let mut r = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let e: Vec<Goldilocks3> = (0..n).map(|_| Goldilocks3::new(Goldilocks::from(r()), Goldilocks::from(r()), Goldilocks::from(r()))).collect();
        let t: Vec<Goldilocks> = (0..n).map(|_| Goldilocks::from(r())).collect();
        let fs: [(&str, fn(&[Goldilocks3], &[Goldilocks]) -> Goldilocks3); 3] = [("v0", dot3_base), ("v1", v1), ("v2", v2)];
        let want = dot3_base(&e, &t);
        for (name, f) in fs {
            assert_eq!(f(&e, &t), want, "{name}");
            let t0 = std::time::Instant::now();
            let mut z = want;
            for _ in 0..reps { z += f(&e, &t); }
            let ns = t0.elapsed().as_secs_f64() * 1e9 / (reps * n) as f64;
            println!("BENCH {name} {ns:.3} ns per entry {z:?}");
        }
    }
}

#[cfg(test)]
mod rope_contract_tests {
    use super::*;

    fn xs(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    fn rnd_ext(x: &mut u64) -> Ext {
        ext_from_coords(core::array::from_fn(|_| Goldilocks::from(xs(x))))
    }

    fn naive(a: &[Ext], t: &[Goldilocks], lo: usize) -> Vec<Ext> {
        let z = ext_from_coords([Goldilocks::from(0u64); EXT_DEGREE]);
        let mut r = vec![z; lo];
        for (h, ah) in a.iter().enumerate() {
            for l in 0..lo {
                r[l] += *ah * lift(t[h * lo + l]);
            }
        }
        r
    }

    #[test]
    fn rope_contract_refuses_a_shape_mismatch_by_name() {
        let z = Goldilocks::from(0u64);
        let a = vec![ext_from_coords([z; EXT_DEGREE]); 3];
        assert_eq!(rope_contract(&a, &[z; 11], &[z; 12], 4), Err("RopeContractShape"));
        assert_eq!(rope_contract(&a, &[z; 12], &[z; 11], 4), Err("RopeContractShape"));
        assert_eq!(rope_contract(&a, &[z; 13], &[z; 13], 4), Err("RopeContractShape"));
        assert!(rope_contract(&a, &[z; 12], &[z; 12], 4).is_ok());
    }

    #[test]
    fn rope_contract_scaled_tables_equal_the_naive_sum() {
        let mut x = 0x7777_1234_5678_9ABCu64;
        // entries I * 2^-f with centred integers I; |I| < 2^23 is the fast path
        for (f, bound) in [(0u32, 1u64 << 10), (21, (1 << 23) - 1), (30, 1 << 20), (21, 1 << 23), (21, 1 << 40)] {
            let inv = Goldilocks::from(1u64 << f);
            let inv = ark_ff::Field::inverse(&inv).unwrap();
            for (rows, lo) in [(1usize, 4usize), (5, 6), (512, 130), (64, 1024)] {
                let mut mk = |x: &mut u64| {
                    let v = xs(x) % (2 * bound + 1);
                    let i = if v <= bound { Goldilocks::from(v) } else { -Goldilocks::from(v - bound) };
                    i * inv
                };
                let cs: Vec<Goldilocks> = (0..rows * lo).map(|_| mk(&mut x)).collect();
                let ss: Vec<Goldilocks> = (0..rows * lo).map(|_| mk(&mut x)).collect();
                let a: Vec<Ext> = (0..rows).map(|_| rnd_ext(&mut x)).collect();
                let (ra, rb) = rope_contract(&a, &cs, &ss, lo).unwrap();
                assert_eq!((ra, rb), (naive(&a, &cs, lo), naive(&a, &ss, lo)), "f {f} bound {bound} {rows}x{lo}");
                crate::simd_dot::set_scalar_only(true);
                let (ra, rb) = rope_contract(&a, &cs, &ss, lo).unwrap();
                crate::simd_dot::set_scalar_only(false);
                assert_eq!((ra, rb), (naive(&a, &cs, lo), naive(&a, &ss, lo)), "scalar f {f} bound {bound} {rows}x{lo}");
            }
        }
    }

    /// A pool of 1 thread (the plain loop) and pools of 2, 7 and 16 threads (chunked cells) give the same sums, on a scaled
    /// (small signed) table pair and on a full-width one, both at lo past the chunk gate; a dropped row changes them.
    #[test]
    fn rope_contract_pooled_equals_the_serial_loop() {
        let pool = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool");
        let mut x = 0x5151_AAAA_0F0F_1234u64;
        let bound = (1u64 << 20) - 1;
        for (rows, lo) in [(3usize, 64usize), (40, 130), (64, 1024)] {
            let a: Vec<Ext> = (0..rows).map(|_| rnd_ext(&mut x)).collect();
            let sg = |x: &mut u64| {
                let v = xs(x) % (2 * bound + 1);
                if v <= bound { Goldilocks::from(v) } else { -Goldilocks::from(v - bound) }
            };
            let small: [Vec<Goldilocks>; 2] = core::array::from_fn(|_| (0..rows * lo).map(|_| sg(&mut x)).collect());
            let wide: [Vec<Goldilocks>; 2] = core::array::from_fn(|_| (0..rows * lo).map(|_| Goldilocks::from(xs(&mut x))).collect());
            for (name, t) in [("small", &small), ("wide", &wide)] {
                let want = pool(1).install(|| rope_contract(&a, &t[0], &t[1], lo)).unwrap();
                assert_eq!(want, (naive(&a, &t[0], lo), naive(&a, &t[1], lo)), "{name} serial vs naive {rows}x{lo}");
                for n in [2usize, 7, 16] {
                    let got = pool(n).install(|| rope_contract(&a, &t[0], &t[1], lo)).unwrap();
                    assert_eq!(got, want, "{name} at {n} threads {rows}x{lo}");
                }
                let dropped = pool(7).install(|| rope_contract(&a[1..], &t[0][lo..], &t[1][lo..], lo)).unwrap();
                assert_ne!(dropped, want, "comparator control: {name} with a dropped row must differ");
            }
        }
    }

    /// The cached transpose is reused only while the words are equal: with a pool of 16, a table that differs from the cached
    /// one in 1 word (first, middle or last, in 3 different 4096-word chunks) is NOT served from the cache.
    #[test]
    fn rope_contract_cache_refuses_a_stale_table_in_a_pool() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(16).build().expect("pool");
        let mut x = 0x0BAD_C0DE_1234_4321u64;
        let (rows, lo) = (64usize, 1024usize); // 65536 words: past the parallel compare gate
        let a: Vec<Ext> = (0..rows).map(|_| rnd_ext(&mut x)).collect();
        let c: Vec<Goldilocks> = (0..rows * lo).map(|_| Goldilocks::from(xs(&mut x))).collect();
        let s: Vec<Goldilocks> = (0..rows * lo).map(|_| Goldilocks::from(xs(&mut x))).collect();
        for at in [0usize, rows * lo / 2 + 17, rows * lo - 1] {
            let mut c2 = c.clone();
            c2[at] += Goldilocks::from(1u64);
            let (w1, w2, w3) = pool.install(|| {
                let w1 = rope_contract(&a, &c, &s, lo).unwrap();
                let w2 = rope_contract(&a, &c2, &s, lo).unwrap();
                let w3 = rope_contract(&a, &c, &s, lo).unwrap();
                (w1, w2, w3)
            });
            assert_eq!(w1, (naive(&a, &c, lo), naive(&a, &s, lo)), "first call, word {at}");
            assert_eq!(w2, (naive(&a, &c2, lo), naive(&a, &s, lo)), "stale cache served for a changed word {at}");
            assert_eq!(w3, w1, "back to the first table, word {at}");
            assert_ne!(w2.0, w1.0, "control: the changed word must change the contraction (word {at})");
        }
    }

    /// Inside a `RopeScope` the compare of the cached transposes runs once, not once per call, and the answers are the
    /// plain ones. Compare counts are per thread, read inside a private pool of 1.
    #[test]
    fn rope_scope_skips_the_repeated_compare_and_keeps_every_sum() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
        let mut x = 0x7777_1111_2222_3333u64;
        let (rows, lo) = (16usize, 256usize);
        let a: Vec<Ext> = (0..rows).map(|_| rnd_ext(&mut x)).collect();
        let bound = (1u64 << 20) - 1;
        let sg = |x: &mut u64| {
            let v = xs(x) % (2 * bound + 1);
            if v <= bound { Goldilocks::from(v) } else { -Goldilocks::from(v - bound) }
        };
        let c: Vec<Goldilocks> = (0..rows * lo).map(|_| sg(&mut x)).collect();
        let s: Vec<Goldilocks> = (0..rows * lo).map(|_| sg(&mut x)).collect();
        let want = (naive(&a, &c, lo), naive(&a, &s, lo));
        pool.install(|| {
            // warm the cache with the plain path, then 5 plain calls compare twice each
            assert_eq!(rope_contract(&a, &c, &s, lo).unwrap(), want);
            let n0 = ROPE_COMPARES.with(|n| n.get());
            for _ in 0..5 {
                assert_eq!(rope_contract(&a, &c, &s, lo).unwrap(), want);
            }
            let plain = ROPE_COMPARES.with(|n| n.get()) - n0;
            assert_eq!(plain, 10, "control: the plain path compares c and s on every call");
            // 5 scoped calls compare once per table (the first call), then never
            let n1 = ROPE_COMPARES.with(|n| n.get());
            {
                let _scope = rope_scope(&c, &s);
                for _ in 0..5 {
                    assert_eq!(rope_contract(&a, &c, &s, lo).unwrap(), want);
                }
            }
            let scoped = ROPE_COMPARES.with(|n| n.get()) - n1;
            assert_eq!(scoped, 2, "the scoped path compares c and s once, on its first call");
        });
    }

    /// The scope never serves a table whose words differ: another slice inside the scope, the same address with a changed
    /// word after the scope ended, a later scope over the changed table, and a nested scope all give the naive sums.
    #[test]
    fn rope_scope_never_serves_a_stale_table() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
        let mut x = 0x4242_0000_5151_9999u64;
        let (rows, lo) = (16usize, 256usize);
        let a: Vec<Ext> = (0..rows).map(|_| rnd_ext(&mut x)).collect();
        let mut c: Vec<Goldilocks> = (0..rows * lo).map(|_| Goldilocks::from(xs(&mut x) % (1 << 20))).collect();
        let s: Vec<Goldilocks> = (0..rows * lo).map(|_| Goldilocks::from(xs(&mut x) % (1 << 20))).collect();
        let mut other = c.clone();
        other[rows * lo - 1] += Goldilocks::from(1u64);
        let chk = |c: &[Goldilocks], s: &[Goldilocks], what: &str| {
            assert_eq!(rope_contract(&a, c, s, lo).unwrap(), (naive(&a, c, lo), naive(&a, s, lo)), "{what}");
        };
        pool.install(|| {
            {
                let _scope = rope_scope(&c, &s);
                chk(&c, &s, "pinned, first call");
                chk(&c, &s, "pinned, cached");
                // another table (other address) inside the scope: its own compare, its own sums
                chk(&other, &s, "other table inside the scope");
                chk(&c, &s, "pinned again after the other table");
                // a nested scope over another table, then back to the outer pin
                {
                    let _inner = rope_scope(&other, &s);
                    chk(&other, &s, "inner pinned");
                    chk(&c, &s, "outer table inside the inner scope");
                }
                chk(&c, &s, "outer pinned after the inner scope");
            }
            // same address, 1 changed word, after the scope ended
            c[rows * lo / 2] += Goldilocks::from(1u64);
            chk(&c, &s, "changed word, no scope");
            {
                let _scope = rope_scope(&c, &s);
                chk(&c, &s, "changed word, a later scope");
                chk(&c, &s, "changed word, later scope cached");
            }
            // the changed table differs from the old one (control: the comparison is live)
            let before = naive(&a, &other, lo);
            let after = naive(&a, &c, lo);
            assert_ne!(before, after, "control: the changed words must change the contraction");
        });
    }

    /// A scope that ends out of order fails closed: it panics, clears the pin and the cache pin, and the next call on
    /// a table changed at the same address is never served from the cache. In-order ends do not panic (control).
    #[test]
    fn rope_scope_dropped_out_of_order_fails_closed() {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
        let mut x = 0x5151_2222_7777_0001u64;
        let (rows, lo) = (16usize, 256usize);
        let a: Vec<Ext> = (0..rows).map(|_| rnd_ext(&mut x)).collect();
        let mut c: Vec<Goldilocks> = (0..rows * lo).map(|_| Goldilocks::from(xs(&mut x) % (1 << 20))).collect();
        let s: Vec<Goldilocks> = (0..rows * lo).map(|_| Goldilocks::from(xs(&mut x) % (1 << 20))).collect();
        let other = s.clone();
        let chk = |c: &[Goldilocks], what: &str| {
            assert_eq!(rope_contract(&a, c, &s, lo).unwrap(), (naive(&a, c, lo), naive(&a, &s, lo)), "{what}");
        };
        let pin_open = || ROPE_PIN.with(|p| p.get().is_some());
        pool.install(|| {
            // control: in-order ends (nested, then outer) do not panic and leave no pin behind
            {
                let outer = rope_scope(&c, &s);
                let inner = rope_scope(&other, &s);
                assert!(catch_unwind(AssertUnwindSafe(|| drop(inner))).is_ok(), "in-order inner end must not panic");
                assert!(catch_unwind(AssertUnwindSafe(|| drop(outer))).is_ok(), "in-order outer end must not panic");
            }
            assert!(!pin_open(), "control: no pin after in-order ends");
            // out of order: the outer scope ends while the inner one is still open
            let outer = rope_scope(&c, &s);
            chk(&c, "pinned, first call");
            chk(&c, "pinned, cached (cache pin set)");
            let inner = rope_scope(&other, &s);
            assert!(catch_unwind(AssertUnwindSafe(|| drop(outer))).is_err(), "out-of-order end must panic");
            assert!(!pin_open(), "the pin of a scope ended out of order is cleared");
            let stale = ROPE_T.with(|t| t.borrow().as_ref().and_then(|x| x.pin));
            assert!(stale.is_none(), "the cache pin of the dead scope is cleared");
            // the table at the same address changes: the next call must read the new words
            c[rows * lo / 3] += Goldilocks::from(1u64);
            chk(&c, "changed word after the out-of-order end");
            assert!(catch_unwind(AssertUnwindSafe(|| drop(inner))).is_err(), "the inner scope is no longer the innermost");
            assert!(!pin_open());
            chk(&c, "changed word, no scope");
            // a panic that is already unwinding is never doubled: no abort, the unwind reaches catch_unwind
            let r = catch_unwind(AssertUnwindSafe(|| {
                let _g = rope_scope(&c, &s);
                panic!("planted");
            }));
            assert!(r.is_err());
            assert!(!pin_open(), "an unwind restores the pin");
        });
    }

    #[test]
    fn rope_contract_equals_the_naive_sum() {
        let mut x = 0x1234_5678_9abc_def1u64;
        let pm1 = Goldilocks::from(P - 1);
        // rows and widths that are not powers of 2, and a wide case past 1 tile
        for (rows, lo) in [(1usize, 1usize), (3, 5), (7, 100), (513, 130), (2, 1024)] {
            let a: Vec<Ext> = (0..rows).map(|_| rnd_ext(&mut x)).collect();
            let c: Vec<Goldilocks> = (0..rows * lo).map(|_| Goldilocks::from(xs(&mut x))).collect();
            let s: Vec<Goldilocks> = (0..rows * lo).map(|_| Goldilocks::from(xs(&mut x))).collect();
            let (ra, rb) = rope_contract(&a, &c, &s, lo).unwrap();
            assert_eq!((ra, rb), (naive(&a, &c, lo), naive(&a, &s, lo)), "{rows}x{lo}");
            let amax = vec![ext_from_coords([pm1; EXT_DEGREE]); rows];
            let m = vec![pm1; rows * lo];
            let (ra, rb) = rope_contract(&amax, &m, &m, lo).unwrap();
            assert_eq!((ra, rb), (naive(&amax, &m, lo), naive(&amax, &m, lo)), "max {rows}x{lo}");
            // small signed entries (negatives are p - |v|), and the fallback edge
            for bound in [1u64 << 20, 1u64 << 54, (1u64 << 62) - 1] {
                let sg = |x: &mut u64| {
                    let v = xs(x) % (2 * bound + 1);
                    if v <= bound { Goldilocks::from(v) } else { -Goldilocks::from(v - bound) }
                };
                let cs: Vec<Goldilocks> = (0..rows * lo).map(|_| sg(&mut x)).collect();
                let ss: Vec<Goldilocks> = (0..rows * lo).map(|_| sg(&mut x)).collect();
                let (ra, rb) = rope_contract(&a, &cs, &ss, lo).unwrap();
                assert_eq!((ra, rb), (naive(&a, &cs, lo), naive(&a, &ss, lo)), "bound {bound} {rows}x{lo}");
            }
            let z = vec![Goldilocks::from(0u64); rows * lo];
            let (ra, _) = rope_contract(&a, &z, &z, lo).unwrap();
            assert_eq!(ra, naive(&a, &z, lo), "zero {rows}x{lo}");
        }
    }
}

#[cfg(test)]
mod from_canon_tests {
    use super::*;

    #[test]
    fn dot_soa_equals_the_field_fold() {
        let mut x = 0x1357_9BDF_2468_ACE1u64;
        let mut r = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let ymax = (1u32 << crate::simd_dot::Y_BITS) - 1;
        let g = Goldilocks::from;
        for n in [0usize, 1, 3, 4097, 100_000] {
            let e3: Vec<Goldilocks3> = (0..n).map(|_| Goldilocks3::new(g(r()), g(r()), g(r()))).collect();
            let e2: Vec<Goldilocks2> = (0..n).map(|_| Goldilocks2::new(g(r()), g(r()))).collect();
            let maxe3 = vec![Goldilocks3::new(g(P - 1), g(P - 1), g(P - 1)); n];
            for t in [
                (0..n).map(|_| (r() as u32) & ymax).collect::<Vec<u32>>(),
                vec![ymax; n],
                vec![0u32; n],
            ] {
                let tb: Vec<Goldilocks> = t.iter().map(|&v| g(v as u64)).collect();
                let want3 = |e: &[Goldilocks3]| e.iter().zip(&tb).fold(Goldilocks3::new(g(0), g(0), g(0)), |a, (x, y)| a + *x * Goldilocks3::new(*y, g(0), g(0)));
                let limbs3 = |e: &[Goldilocks3]| [e.iter().map(|x| x.c0.0 .0[0]).collect::<Vec<u64>>(), e.iter().map(|x| x.c1.0 .0[0]).collect(), e.iter().map(|x| x.c2.0 .0[0]).collect()];
                let (l, m) = (limbs3(&e3), limbs3(&maxe3));
                assert_eq!(dot3_soa(&l[0], &l[1], &l[2], crate::simd_dot::Checked::new(&t).unwrap()), want3(&e3), "gf3 n {n}");
                assert_eq!(dot3_soa(&m[0], &m[1], &m[2], crate::simd_dot::Checked::new(&t).unwrap()), want3(&maxe3), "gf3 max n {n}");
                let want2 = e2.iter().zip(&tb).fold(Goldilocks2::new(g(0), g(0)), |a, (x, y)| a + *x * Goldilocks2::new(*y, g(0)));
                let c0: Vec<u64> = e2.iter().map(|x| x.c0.0 .0[0]).collect();
                let c1: Vec<u64> = e2.iter().map(|x| x.c1.0 .0[0]).collect();
                assert_eq!(dot2_soa(&c0, &c1, crate::simd_dot::Checked::new(&t).unwrap()), want2, "gf2 n {n}");
            }
        }
    }

    #[test]
    fn from_canon_equals_from_u64() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut vs = vec![0u64, 1, 2, P - 1, P, P + 1, u64::MAX, 1 << 62, (1 << 62) - 1, EPS, EPS + 1];
        for _ in 0..100_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            vs.push(x);
        }
        for v in vs {
            assert_eq!(from_canon(v), Goldilocks::from(v), "v {v}");
        }
    }
}
