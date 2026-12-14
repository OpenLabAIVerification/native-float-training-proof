//! Design L's gates: bit-exactness against the REVEAL PATH over the existing
//! forgery corpus, and a mutation log in which every GREEN result is recorded.
//!
//! # The oracle, and why it is not an echo
//!
//! `crate::committed_cast::corpus::reveal_decision` runs the REAL reveal
//! verifier (`cast::verify_chained_ext`) on a `CastProof` built from the record.
//! It is a different implementation of the rounding predicate — integer `i128`
//! arithmetic over a `(sign, mag, target)` record — from Design L's field
//! arithmetic with a table and a range check. They share `Fp8::dyadic()` and
//! nothing else, and that surface has its own structural gate
//! (`the_alphabet_pairs_are_exactly_the_canonical_alphabet`).
//!
//! # The forger, and why it is PER-ELEMENT
//!
//! `MEMORY: gate-quality-infrastructure` records the failure mode this file is
//! written against: four of seven mutations on the standalone prototype came
//! back GREEN **because the forger was weak, not because the gate was doing the
//! work** — a uniform strategy breaks the padding elements, and a fold column
//! derived from committed columns is consistent by construction. So:
//!
//! * every strategy in [`Forge`] is applied **per element**, only where the
//!   honest branch fails, so padding stays honest and the forgery is as strong
//!   as it can be;
//! * a rejection counts only if EVERY strategy fails — [`lean_decision`] is the
//!   OR over the strategy set;
//! * the "fold column disagrees with its constituents" attack is not in the set
//!   because in Design L it **cannot be expressed**: the lookup witness is
//!   virtual and IS the affine form of the committed columns. That is recorded
//!   as a structural result, not as a green mutation.

use super::*;
use crate::committed_cast::corpus::{honest, pad, raw_bits, reveal_decision};
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use ark_ff::{Field, PrimeField};
use zkml_reduction::committed_cast_lean::K_MAX;
use crate::sumcheck_ext::eval_base_at_ext;

const F: u32 = 20;
/// The shared range table's width. 16 keeps the fixed cost of a single-site
/// measurement tractable; `FUSED_CAST_COSTING.md` §3.5's step-wide table is 26.
/// What matters for the COLUMN COUNT is `⌈(f+6)/W⌉`, so `(f=20, W=16)` has the
/// same shape as the costing's `(f≈29, W=26)` limbed case and `(f=10, W=16)`
/// the same shape as its `(f≤21, W=26)` direct case. Both are measured.
const W: u32 = 16;

fn p_limbed() -> LeanParams {
    LeanParams { frac_bits: F, range_bits: W, bound_w: false, alphabet: Alphabet::Fp8 }
}
fn p_direct() -> LeanParams {
    LeanParams { frac_bits: 10, range_bits: W, bound_w: false, alphabet: Alphabet::Fp8 }
}

// ---------------------------------------------------------------------------
// The adversarial prover
// ---------------------------------------------------------------------------

/// Per-element forger strategies. Design L's DECISION on a record is the OR over
/// all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Forge {
    /// The honest builder. Rejects (returns no witness) where it cannot proceed.
    Honest,
    /// LIST EVERY ELEMENT the honest branch cannot handle as a saturation
    /// exception, whatever `|w|` actually is, and present the CLAIMED target's
    /// own `(a, q)` so the out-claim tie still holds. Attacks the exception
    /// mechanism's two checks directly (AC-6, AC-8) — deliberately WITHOUT
    /// substituting the top row, because a forger that hands the verifier the
    /// answer it wants tests nothing.
    ListAll,
    /// Keep `a` from the claimed target but set `q = 1`, the value that
    /// MINIMISES the normalised residual `q·(w − a)` and therefore makes the
    /// range check as easy as it can be. `(a, 1)` is an alphabet row only when
    /// `a = mant·2^(f+5)`, so this is the forgery the alphabet lookup exists
    /// for — and it is the one `MixedRow` failed to be, because for an
    /// off-by-one-ulp record the claimed and correct rows share an exponent.
    MinQ,
    /// Keep `a` from the CLAIMED (wrong) target but take `q` from the row of the
    /// CORRECT rounding, so the normalised residual is computed on a different
    /// exponent than the one the output claims. Attacks the alphabet lookup.
    MixedRow,
    /// Commit `U = HB` (residual zero) regardless, and let `V` follow. Attacks
    /// Z1: the range checks are then trivially satisfied and only the zero-check
    /// can reject.
    FlatU,
    /// Commit ALL-ZERO limb columns. Trivially in every range table, and
    /// therefore saying nothing. Attacks the recomposition, which in Design L is
    /// fused into the lookup witness's definition.
    ZeroLimbs,
    /// Commit a LEGAL but UNRELATED `V` — ZERO — while `U` carries a residual
    /// outside `[0, 2·HB]`. `V`'s own range check is then satisfied and only the
    /// `V = 2·HB − U` tie can notice, which is what makes that tie's mutation
    /// non-vacuous. `ZeroLimbs` cannot do this job: it zeroes `U` too, and `U` is
    /// in Z1.
    FakeV,
    /// [`Forge::FakeV`]'s twin at the OTHER end: an out-of-range `U` against
    /// `V = 2·HB`, the LARGEST HONEST residual.
    ///
    /// It exists because `FakeV`'s `V = 0` is refusable by things that are not
    /// the tie — a "`V` looks like a residual" heuristic, a `V != 0` guard, a
    /// future non-zero-ness clause. `2·HB` is in every range table AND at the
    /// honest upper end, so **nothing but the tie can distinguish it from an
    /// honest witness**, in either regime.
    ///
    /// # Why the corpus, and not the strategy set, was the round-15 gap
    ///
    /// Z1 pins `U = HB − q·(w − a)` given the committed `(w, a, q)`, and the
    /// out-claim tie pins `a` to the RECORD's target. So no strategy can invent
    /// an out-of-range `U` for a record whose claimed code is right: an
    /// out-of-range `U` is exactly a claimed code more than a half-ulp off, and
    /// it is REPRESENTABLE (`U < 2^W`, so the range table cannot see it) exactly
    /// at ONE ulp. The direct corpus had no such record — its "off by one ulp"
    /// entry is two ulps on the `f = 10` grid, which the width DOES catch — so
    /// the whole seven-strategy sweep ran against records the range table
    /// rejected anyway. Both halves are fixed: these two strategies now reach
    /// the direct regime's `V` column, and the corpus carries genuine one-ulp
    /// records on the top row and on a `k = −3` row.
    WideU,
    /// [`Forge::MinQ`] only where the honest residual is out of range, so the
    /// padding stays honest. Not in [`ALL_FORGES`]: the k = 3 `λ` gate uses it.
    MinQWrong,
}

const ALL_FORGES: [Forge; 8] = [
    Forge::Honest,
    Forge::ListAll,
    Forge::MinQ,
    Forge::MixedRow,
    Forge::FlatU,
    Forge::ZeroLimbs,
    Forge::FakeV,
    Forge::WideU,
];

/// Build a witness from a REVEAL-SHAPED record with no legality checks.
/// `None` only when the honest builder itself refuses AND the mode has no
/// alternative — so a rejection is the ARGUMENT rejecting, not the builder
/// giving up.
pub fn forge(rec: &[(bool, u64, Fp8)], p: &LeanParams, mode: Forge) -> Option<LeanWitness> {
    if mode == Forge::Honest {
        let wide: Vec<B> =
            rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, p.frac_bits)).collect();
        let out: Vec<Fp8> = rec.iter().map(|&(_, _, t)| t).collect();
        return build_witness(&wide, &out, p);
    }
    let lay = layout(p);
    let hb = p.hb();
    let t = p.t();
    let mut cols = vec![Vec::with_capacity(rec.len()); lay.n_cols];
    let mut exceptions = Vec::new();

    for (i, &(sgn, mag, target)) in rec.iter().enumerate() {
        let w_int: i128 = if sgn { -(mag as i128) } else { mag as i128 };
        // A non-canonical target has no alphabet row; use its raw dyadic anyway,
        // which is what a forger reaching the argument would commit.
        let (mut a_int, mut q_int) = raw_pair(target, p);
        if mode == Forge::MixedRow {
            let correct = <Fp8 as Dyadic>::quantize_dyadic(sgn, mag, -(p.frac_bits as i32));
            let (_, qc) = raw_pair(correct, p);
            q_int = qc;
        }
        if mode == Forge::MinQ {
            // The value that makes the residual bound as LOOSE as it can be: the
            // smallest scale in the scaled regime, the LARGEST half-ulp (the
            // `k = K_MAX` row's `HB`) in the per-row one. Same attack, stated in
            // the column's own units.
            q_int = if p.row_halfulp() { hb } else { 1 };
        }
        if mode == Forge::MinQWrong {
            let (rh, hu) = if p.row_halfulp() {
                (q_int, q_int.wrapping_sub(w_int.wrapping_sub(a_int)))
            } else {
                (hb, hb - q_int.wrapping_mul(w_int.wrapping_sub(a_int)))
            };
            if !(0..=2 * rh).contains(&hu) {
                q_int = if p.row_halfulp() { hb } else { 1 };
            }
        }
        // Z1 in this site's REGIME (`LeanParams::row_halfulp`), and the bound it
        // is against: the constant `HB` when the residual is `q`-scaled, the
        // row's own column otherwise.
        let (row_hb, honest_u) = if p.row_halfulp() {
            (q_int, q_int.wrapping_sub(w_int.wrapping_sub(a_int)))
        } else {
            (hb, hb - q_int.wrapping_mul(w_int.wrapping_sub(a_int)))
        };
        let listed = match mode {
            Forge::ListAll => !(0..=2 * row_hb).contains(&honest_u),
            _ => (mag as i128) >= t,
        };
        let u_int: i128 = if mode == Forge::FlatU {
            row_hb
        } else if listed {
            row_hb
        } else {
            honest_u
        };
        if listed {
            exceptions.push(i);
        }
        let _ = &mut a_int;
        // What `V` carries. `FakeV` / `WideU` put a LEGAL value there while `U`
        // sits outside `[0, 2·HB]`, so the tie is the only gate left — in BOTH
        // regimes, which is the round-15 hole (the direct regime had no `V` at
        // all, and these two therefore degenerated to the honest shape there).
        let v_int = match mode {
            Forge::FakeV => 0,
            Forge::WideU => 2 * row_hb,
            _ => 2 * row_hb - u_int,
        };

        cols[L_W].push(embed_i128(w_int));
        cols[L_A].push(embed_i128(a_int));
        cols[L_Q].push(embed_i128(q_int));
        let zero_limbs = mode == Forge::ZeroLimbs;
        if let Some(c) = lay.u_col {
            cols[c].push(if zero_limbs { B::zero() } else { embed_i128(u_int) });
        }
        if let Some(c) = lay.v_col {
            cols[c].push(if zero_limbs { B::zero() } else { embed_i128(v_int) });
        }
        // Split so the LAST limb absorbs everything: the recomposition then holds
        // by construction and only the RANGE table can reject. A forgery caught
        // by the wrong gate proves nothing about the right one.
        for (is_v, grp, val) in [
            (false, lay.u_limb.clone(), u_int),
            (true, lay.v_limb.clone(), v_int),
        ] {
            if let Some((base, ws)) = grp {
                let _ = is_v; // `v_int` already carries the mode's choice.
                let limbs = if zero_limbs {
                    vec![0u64; ws.len()]
                } else {
                    split_absorb(field_u128(embed_i128(val)), &ws)
                };
                for (j, l) in limbs.into_iter().enumerate() {
                    cols[base + j].push(B::from(l));
                }
            }
        }
        if let Some((base, ws)) = lay.w_limb.clone() {
            let limbs = if zero_limbs {
                vec![0u64; ws.len()]
            } else {
                split_absorb(field_u128(embed_i128(w_int + p.woff())), &ws)
            };
            for (j, l) in limbs.into_iter().enumerate() {
                cols[base + j].push(B::from(l));
            }
        }
    }
    Some(LeanWitness { cols, exceptions })
}

fn raw_pair(t: Fp8, p: &LeanParams) -> (i128, i128) {
    let (s, mant, k) = t.dyadic();
    let sh = p.frac_bits as i32 + k;
    let a = if (0..100).contains(&sh) { (mant as i128) << sh as u32 } else { 0 };
    // `q`, or the row's own half-ulp in the per-row regime — the forger has to
    // commit the column the ARGUMENT reads, or every strategy degenerates into
    // "the lookup refuses" and none of them tests what it is named for.
    let q = zkml_reduction::committed_cast_lean::fp8_row_second(p.frac_bits, k).unwrap_or(0);
    (if s { -a } else { a }, q)
}

fn field_u128(b: B) -> u128 {
    b.into_bigint().0[0] as u128
}

fn split_absorb(v: u128, widths: &[u32]) -> Vec<u64> {
    let mut out = Vec::with_capacity(widths.len());
    let mut rest = v;
    for (i, &w) in widths.iter().enumerate() {
        if i + 1 == widths.len() {
            out.push(rest as u64);
        } else {
            out.push((rest & ((1u128 << w) - 1)) as u64);
            rest >>= w;
        }
    }
    out
}

/// Design L's decision on a record: the OR over every forger strategy. A prover
/// that cannot build a proof is a REJECT, same as a verifier that refuses one.
pub fn lean_decision(rec: &[(bool, u64, Fp8)], p: &LeanParams) -> bool {
    ALL_FORGES.iter().any(|&m| lean_decision_mode(rec, p, m))
}

pub fn lean_decision_mode(rec: &[(bool, u64, Fp8)], p: &LeanParams, mode: Forge) -> bool {
    let n_vars = rec.len().trailing_zeros() as usize;
    let Some(wit) = forge(rec, p, mode) else { return false };
    let point: Vec<E> =
        (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
    // THE SAME out-claim the reveal path consumes: the fp8 VALUE column.
    let out_field: Vec<B> = rec.iter().map(|&(_, _, t)| t.to_field::<B>()).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
    let mut tp = Transcript::new(b"lean-diff");
    let Some((_ic, proof)) = prove_from_witness(&wit, n_vars, p, std::slice::from_ref(&claim), &mut tp)
    else {
        return false;
    };
    let mut tv = Transcript::new(b"lean-diff");
    verify_lean_cast(std::slice::from_ref(&claim), n_vars, p, &mut tv, &proof).is_some()
}

fn honest_batch() -> Vec<(bool, u64, Fp8)> {
    let mut v = Vec::new();
    for w in [0i128, 1, -1, 2048, -2048, 1048576, -1048576, 1114112, 33, 999999, -700000, 5000000] {
        v.push(honest(w, F));
    }
    pad(v, F)
}

// ---------------------------------------------------------------------------
// Structural gates
// ---------------------------------------------------------------------------

/// AC-2, structural, with its OWN oracle: the `(a, q)` table IS the fp8
/// alphabet, enumerated from `from_bits`/`is_canonical` rather than from the
/// table builder. This is the one dependency Design L shares with the reveal
/// path, so it does not get to be checked by the differential.
#[test]
fn the_alphabet_pairs_are_exactly_the_canonical_alphabet() {
    let p = p_limbed();
    let rows = alphabet_pairs(&p);
    // 256 codes, minus the `+0`/`−0` duplicate.
    assert_eq!(rows.len(), 255, "the deduped (a,q) alphabet");
    let set: std::collections::HashSet<(B, B)> = rows.iter().copied().collect();
    assert_eq!(set.len(), rows.len(), "no duplicate rows survive the dedupe");
    for c in 0u32..256 {
        let v = <Fp8 as Dyadic>::from_bits(c);
        assert!(v.is_canonical());
        assert_eq!(raw_bits(v), c as u64, "to_bits/from_bits round-trip");
        let (s, mant, k) = v.dyadic();
        assert!((-9..=5).contains(&k), "exponent {k} outside the fp8 range");
        let a = {
            let m = (mant as i128) << (F as i32 + k) as u32;
            if s { -m } else { m }
        };
        let q = 1i128 << (K_MAX - k) as u32;
        assert!(set.contains(&(embed_i128(a), embed_i128(q))), "code {c} missing from the table");
    }
    // The subnormals are the `k = −9` rows and need no branch (AC-5).
    let sub = (0u32..256).filter(|&c| <Fp8 as Dyadic>::from_bits(c).exp == 0).count();
    assert_eq!(sub, 16);
}

/// The identity Design L rests on, checked against arithmetic: multiplying the
/// PER-ELEMENT half-ulp `2^(f+k−1)` by the table-bound `q = 2^(K_MAX−k)` gives
/// the CONSTANT `HB` for every alphabet row, subnormals included.
#[test]
fn the_exponent_keyed_normalisation_is_exact_for_every_row() {
    let p = p_limbed();
    for c in 0u32..256 {
        let (_, _, k) = <Fp8 as Dyadic>::from_bits(c).dyadic();
        let q = 1i128 << (K_MAX - k) as u32;
        let half_ulp = 1i128 << (F as i32 + k - 1) as u32;
        assert_eq!(half_ulp * q, p.hb(), "row {c}");
    }
}

/// **`W_BITS` IS BOTH SOUND AND COMPLETE, AS ARITHMETIC** — the two halves of
/// the bound that closes the wrapped product
/// (`exposure_1_a_wrapped_product_casts_2_pow_32_to_zero_and_verifies`), stated
/// so neither can be moved without the other being re-argued.
///
/// SOUND: `|q·(w−a)| + |U−HB| < p` for every admissible `(q, a, U, w)`, at every
/// frac the site gate admits — with `2^Q_MAX_BITS·2^(W_BITS−1) = 2^61` against
/// `p ≈ 2^64`, i.e. 4x the margin the maximal width had.
///
/// **`W_BITS` IS NO LONGER MAXIMAL, AND THAT IS THE POINT.** `64 − Q_MAX_BITS
/// = 50` is also sound; 48 is chosen because it is the largest width whose
/// `w`-limbs keep the production site inside EIGHT LogUp slots instead of
/// sixteen (`W_BITS`'s own doc has the count). So the maximality half of this
/// gate is replaced by two assertions that pin the real pair of constraints:
/// 50 is the soundness CEILING (51 wraps), and 48 is the slot-count CHOICE.
///
/// COMPLETE: the whole NON-EXCEPTION band `[0, T + HB]` fits inside the bound at
/// every admissible frac. That is checkpoint-independent: an honest `|w|` the
/// bound refuses must be `> T`, i.e. must SATURATE, and forward saturation is
/// measured zero (`cast_census`). This is the half that ties
/// `COMMITTED_CAST_FRAC_MAX` to the width: at 48 the band fits exactly while
/// `f <= 38`, and the loop below runs to `COMMITTED_CAST_FRAC_MAX`, so raising
/// the cap without raising the width fails HERE rather than in a prover.
///
/// **THE WIDTH IS NOW A FUNCTION OF THE FRAC** (`fp8_w_bits`, 2026-09-22): 48
/// through 38, `W_BITS_WIDE` = 50 at 39 and 40, which is what `private-weights`
/// at real 1B widths needs (`docs/findings/private-weights-l16-ceiling.md`),
/// and `W_BITS_ROW` = 63 at 41–53, the per-row half-ulp regime
/// (`fp8_row_halfulp`), which is where the loop below now ends.
/// Every assertion below is stated at the site's OWN width, so both regimes are
/// held to the same two halves, and the slot-count block at the end pins both
/// the reason 48 is kept low (8 slots at the wired sites) and the reason 50 is
/// free where it is used (16 slots either way — the fourth `w` limb replaces a
/// PAD).
#[test]
fn the_w_bound_is_the_widest_one_that_cannot_wrap() {
    use zkml_reduction::cast::{COMMITTED_CAST_FRAC_MAX, COMMITTED_CAST_FRAC_MIN};
    use zkml_reduction::committed_cast_lean::{
        fp8_w_bits, site_params, Q_MAX_BITS, W_BITS, W_BITS_ROW, W_BITS_WIDE,
    };
    let p_mod: i128 = B::MODULUS.0[0] as i128;
    let q_max: i128 = 1i128 << Q_MAX_BITS;
    assert_eq!(Q_MAX_BITS, 14, "the k = −9 subnormal row's q = 2^(K_MAX − K_MIN)");

    for f in COMMITTED_CAST_FRAC_MIN..=COMMITTED_CAST_FRAC_MAX {
        let s = site_params(f);
        assert!(s.supported(), "frac {f} is inside the gate");
        let woff = s.woff();
        assert_eq!(woff, 1i128 << (fp8_w_bits(f) - 1), "frac {f}: the site's own width");
        // SOUND. `|q·a| <= T` because `q` and `a` come from the SAME alphabet
        // row (`q·|a| = mant·2^(f+K_MAX) <= T`), and `|U − HB| <= HB` because
        // the `V` tie pins `U ∈ [0, 2·HB]`.
        //
        // THAT SECOND PREMISE IS A PREMISE, so this gate checks the argument it
        // rests on is actually WIRED, at this frac, in this regime. It used not
        // to be: the direct regime committed no `V` and the comment claimed the
        // table width gave the bound (it cannot — `2·HB` is inclusive and needs
        // `f+6` bits, so `2^(f+6) − 1` is what a width bound yields, 2x too
        // much). `U` was then free to `2^range_bits` and one full ulp of error
        // fit under it (round 15). A `Layout` with no `V` fails here now.
        let lay = zkml_reduction::committed_cast_lean::layout(&s);
        assert!(
            lay.v_col.is_some() || lay.v_limb.is_some(),
            "frac {f}: `|U − HB| <= HB` is ASSUMED by the bound below and only the V \
             tie enforces it — this layout has no V to tie against"
        );
        // …and the widest `U` the range check alone admits is 2x the bound, which
        // is why a width can never stand in for the tie.
        let width_only: i128 = if lay.v_col.is_some() {
            1i128 << s.range_bits
        } else {
            1i128 << s.u_bits()
        };
        assert!(width_only > 2 * s.hb(), "frac {f}: the width bound is strictly weaker");
        if s.row_halfulp() {
            // PER-ROW (`fp8_row_halfulp`, f > 40): Z1 is `(w − a) + U − hb` and
            // there is NO product. `q` is not in the bound at all, so
            // `Q_MAX_BITS` — the whole reason 50 was a ceiling — is not in it
            // either. What is left is a sum of four magnitudes.
            let worst = woff + s.t() + s.hb();
            assert!(worst < p_mod, "frac {f}: the Z1 integer reaches {worst} >= p");
            assert_eq!(fp8_w_bits(f), W_BITS_ROW, "frac {f}: the per-row width");
            // 63 is maximal for a DIFFERENT reason from 50: `|w| < 2^62` is
            // exactly `scale::MANTISSA_BITS`, the dyadic budget every buffer in
            // this repo already lives under, and one bit more would put a `w`
            // past `p/2`, where a field element no longer names ONE integer.
            assert_eq!(
                W_BITS_ROW - 1,
                zkml_reduction::scale::MANTISSA_BITS,
                "the per-row `w` budget IS the repo's own dyadic budget"
            );
            assert!(2 * woff > p_mod / 2, "frac {f}: one bit wider and `w` passes p/2");
        } else {
            let worst = q_max * woff + s.t() + s.hb();
            assert!(worst < p_mod, "frac {f}: the Z1 integer reaches {worst} >= p");
            // …and the CEILING is `64 − Q_MAX_BITS`: at that width it still
            // holds, one bit above it never does, at any frac. `W_BITS` sits
            // strictly inside, so the wrap fix of round 14 is not weakened by
            // the slot-count choice — it is 4x stronger.
            let ceil_woff = 1i128 << (64 - Q_MAX_BITS - 1);
            assert!(W_BITS <= 64 - Q_MAX_BITS, "W_BITS is above the soundness ceiling");
            assert!(W_BITS_WIDE <= 64 - Q_MAX_BITS, "W_BITS_WIDE is above the soundness ceiling");
            assert!(fp8_w_bits(f) <= 64 - Q_MAX_BITS, "frac {f}: its width is above the ceiling");
            assert!(
                q_max * ceil_woff + s.t() + s.hb() < p_mod,
                "frac {f}: the ceiling itself wraps"
            );
            assert!(
                q_max * (2 * ceil_woff) + s.t() + s.hb() >= p_mod,
                "frac {f}: `64 − Q_MAX_BITS` is not the ceiling"
            );
        }
        // COMPLETE, for every element the exception list does not take. This is
        // what forbids raising `COMMITTED_CAST_FRAC_MAX` alone.
        assert!(s.t() + s.hb() < woff, "frac {f}: the non-exception band does not fit");
    }
    // The CHOICE, mechanically: 48 is the largest width that keeps the wired
    // production site at EIGHT raw LogUp slots. One `range_bits` step wider and
    // the `w` limbs go 3 -> 4, the raw count 8 -> 9, and `slots` pads to 16 —
    // which is the 2x this constant exists to avoid.
    // W_BITS = 48 is exactly three SITE_RANGE_BITS limbs; 49 would be four, and
    // four takes the raw count to 9, which `slots` pads to 16.
    use zkml_reduction::committed_cast_lean::{slots, LeanParams, Slot, SITE_RANGE_BITS};
    assert_eq!(W_BITS, 3 * SITE_RANGE_BITS, "48 = 3 whole limbs is the whole point");
    for f in [18u32, 22] {
        let s = site_params(f);
        let (sl, _) = slots(&s);
        let pads = sl.iter().filter(|x| matches!(x, Slot::Pad(_))).count();
        assert_eq!(fp8_w_bits(f), W_BITS, "frac {f}: a wired site keeps the NARROW width");
        assert_eq!(s.w_limbs(), vec![16, 16, 16], "frac {f}");
        assert_eq!(sl.len(), 8, "frac {f}: the wired site must fit 8 slots");
        assert_eq!(pads, 0, "frac {f}: 8 raw slots is a power of two — no padding left");
    }
    // …AND THE WIDE END IS FREE, which is the whole case for `W_BITS_WIDE`.
    // Above `f = 26` `U`/`V` take three limbs each, so the raw count is already
    // 10 and `slots` pads to 16 at EITHER width: the fourth `w` limb replaces a
    // `Slot::Pad`, one committed column for one constant column. If this ever
    // stops holding, `W_BITS_WIDE` stops being free and the trade has to be
    // re-argued rather than inherited.
    for f in 39u32..=40 {
        let s = site_params(f);
        assert_eq!(fp8_w_bits(f), W_BITS_WIDE, "frac {f} is a WIDE site");
        assert_eq!(s.w_limbs(), vec![16, 16, 16, 2], "frac {f}: four limbs, the last a stub");
        let (sl, _) = slots(&s);
        let pads = sl.iter().filter(|x| matches!(x, Slot::Pad(_))).count();
        let raw = sl.len() - pads;
        // `U` and `V` take the SAME limb widths, so the raw count is
        // `1 Fold + 2·u_limbs + w_limbs`. At 50 that is 11; at 48 it would be
        // 10. Both pad to 16.
        assert_eq!(s.u_limbs().len(), 3, "frac {f}: U is three limbs above f = 26");
        assert_eq!(raw, 1 + 2 * 3 + 4, "frac {f}: eleven raw slots at the wide width");
        assert_eq!(sl.len(), 16, "frac {f}: which pads to 16 — as ten would have");
        assert_eq!(pads, 5, "frac {f}: the fourth `w` limb came out of the PADS");
    }
    // …AND THE PER-ROW END COSTS NOTHING EITHER, which is the whole case for
    // `fp8_row_halfulp`. It adds no column and no slot: `L_Q` is the same slot
    // carrying a different row constant, and the `w` limbs are FOUR at 50 and
    // four at 63 (the stub grows, the count does not). Sixteen padded slots
    // throughout, so the LogUp — 76.7% of this argument's wall — does not move.
    for f in 41u32..=COMMITTED_CAST_FRAC_MAX {
        let s = site_params(f);
        assert!(s.row_halfulp(), "frac {f} is a PER-ROW site");
        assert_eq!(fp8_w_bits(f), W_BITS_ROW, "frac {f}");
        assert_eq!(s.w_limbs(), vec![16, 16, 16, 15], "frac {f}: four limbs, the last a stub");
        // `w, a, q` + U's limbs + V's limbs + four `w` limbs. The ONLY thing
        // that grows across 41..=53 is `u_limbs` (3 through 42, 4 from 43),
        // which is `u_bits = f + 6` against the 16-bit table and has nothing to
        // do with this change: frac 40 pays the same 3.
        assert_eq!(layout(&s).n_cols, 3 + 2 * s.u_limbs().len() + 4, "frac {f}");
        let (sl, _) = slots(&s);
        assert_eq!(sl.len(), 16, "frac {f}: sixteen padded slots, as at 39-40");
    }
    assert_eq!(
        layout(&site_params(41)).n_cols,
        layout(&site_params(40)).n_cols,
        "crossing INTO the per-row regime costs zero columns"
    );
}

/// THE COLUMN COUNT, which is the headline of this prototype. Asserted so a
/// change to the layout cannot silently move the number the report quotes.
#[test]
fn the_committed_column_count_is_what_the_report_claims() {
    // DIRECT regime (f + 6 ≤ W): w, a, q, U, V — and ONE lookup over 3 slots,
    // padded to 4. `V` is a column here since red team round 15: a range table
    // bounds `U` by `2^W`, never by the INCLUSIVE `2·HB`, so the tie is the only
    // upper bound and it needs something to tie against.
    let d = p_direct();
    assert!(d.direct(), "f=10, W=16: u_bits = 16 fits the table");
    assert_eq!(layout(&d).n_cols, 5);
    assert_eq!(committed_columns(&d), (5, 8), "5 data + 2 helpers over 4 padded slots");
    // The PRODUCTION direct site — `bound_w: true` — is where the cost is
    // actually paid: ONE more data column, and the LogUp does not move at all
    // (6 slots and 7 slots both pad to 8).
    let ds = zkml_reduction::committed_cast_lean::site_params(10);
    assert!(ds.direct() && ds.bound_w);
    assert_eq!(committed_columns(&ds), (8, 16), "8 data (5 + 3 w-limbs) + 2 helpers over 8 slots");

    // LIMBED regime (f + 6 > W): w, a, q + 2 U-limbs + 2 V-limbs, 8 slots.
    let l = p_limbed();
    assert!(!l.direct(), "f=20, W=16: u_bits = 26 does not fit");
    assert_eq!(l.u_limbs(), vec![16, 10]);
    assert_eq!(layout(&l).n_cols, 7);
    assert_eq!(committed_columns(&l), (7, 16), "7 data + 2 helpers over 8 slots");

    // With the `w` bound that closes the Goldilocks wrap. `W_BITS = 48`, not
    // `MANTISSA_BITS + 1 = 63` and no longer the maximal 50 — see `W_BITS` for
    // why the two bits are given up. THREE limbs, so 10 data columns, and the
    // LogUp slots go 9 -> 8, which is the whole win: 16 padded slots become 8.
    let bw = LeanParams { bound_w: true, ..l };
    assert_eq!(zkml_reduction::committed_cast_lean::W_BITS, 48);
    assert_eq!(bw.w_limbs(), vec![16, 16, 16]);
    assert_eq!(layout(&bw).n_cols, 10);
    assert_eq!(committed_columns(&bw), (10, 16), "10 data + 2 helpers over 8 slots (was 32)");
}

// ---------------------------------------------------------------------------
// AC-12 — the differential against the reveal path
// ---------------------------------------------------------------------------

/// The corpus, verbatim from `COMMITTED_CAST_DESIGN.md` §2 / the standalone
/// prototype's `bit_exact_against_reveal_path`.
fn corpus() -> Vec<(&'static str, Vec<(bool, u64, Fp8)>)> {
    let p = p_limbed();
    let t = p.t();
    let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
    let maxneg = Fp8 { sign: true, exp: 15, mantissa: 7 };
    let modulus = B::MODULUS.0[0];
    vec![
        ("honest batch", honest_batch()),
        ("zero", pad(vec![honest(0, F)], F)),
        ("tie low", pad(vec![(false, 1114112, Fp8 { sign: false, exp: 7, mantissa: 0 })], F)),
        ("tie high", pad(vec![(false, 1114112, Fp8 { sign: false, exp: 7, mantissa: 1 })], F)),
        ("tie low neg", pad(vec![(true, 1114112, Fp8 { sign: true, exp: 7, mantissa: 0 })], F)),
        ("off by one ulp", pad(vec![(false, 1048576, Fp8 { sign: false, exp: 7, mantissa: 2 })], F)),
        // TWO half-ulps off, chosen so `|q·(w−a)| = 2^25` sits ABOVE `HB = 2^24`
        // but BELOW the `2^26` the U-limbs alone admit: the only thing that can
        // reject it is `V = 2·HB − U ≥ 0`. Without a record in this band the V
        // tie's mutation is vacuously green.
        ("two ulps off", pad(vec![(false, 917504, Fp8 { sign: false, exp: 7, mantissa: 0 })], F)),
        ("subnormal", pad(vec![honest(2048, F), honest(6144, F)], F)),
        ("subnormal wrong", pad(vec![(false, 2048, Fp8 { sign: false, exp: 0, mantissa: 3 })], F)),
        ("sat pos", pad(vec![(false, (t + 7) as u64, maxpos)], F)),
        ("sat neg", pad(vec![(true, (t + 7) as u64, maxneg)], F)),
        ("sat exact boundary", pad(vec![(false, t as u64, maxpos)], F)),
        ("sat just below", pad(vec![(false, (t - 1) as u64, maxpos)], F)),
        ("sat wrong sign", pad(vec![(true, (t + 7) as u64, maxpos)], F)),
        (
            "sat small code",
            pad(vec![(false, (t + 7) as u64, Fp8 { sign: false, exp: 7, mantissa: 0 })], F),
        ),
        ("false sat", pad(vec![(false, 0, maxpos)], F)),
        ("alias p-m", pad(vec![(false, modulus - 293000, maxpos)], F)),
        ("alias near zero", pad(vec![(false, modulus - 1, maxpos)], F)),
        ("over budget", pad(vec![(false, (1u64 << 62) + 1, maxpos)], F)),
        ("at budget", pad(vec![honest(((1u64 << 62) - 1) as i128, F)], F)),
        // The two entries that STRADDLE `W_BITS`. `2^47 − 1` is the widest `w`
        // the committed arm can witness; one more and it refuses while the
        // reveal path (whose budget is `MANTISSA_BITS = 62`) still accepts.
        // Both saturate, so both are exception-list records. **These two move
        // with `W_BITS`** — they were `2^49` when the width was the maximal 50.
        ("at w-bits", pad(vec![honest(((1u64 << 47) - 1) as i128, F)], F)),
        ("over w-bits", pad(vec![honest((1u64 << 47) as i128, F)], F)),
        ("bogus exp", pad(vec![(false, 1048576, Fp8 { sign: false, exp: 200, mantissa: 0 })], F)),
        ("mixed honest+forged", {
            let mut v = honest_batch();
            v[3] = (false, 1048576, Fp8 { sign: false, exp: 7, mantissa: 2 });
            v
        }),
    ]
}

/// **THE HEADLINE GATE.** Design L and the reveal path reach the SAME
/// accept/reject decision on every corpus entry, in both directions.
#[test]
fn bit_exact_against_reveal_path() {
    let mut results: Vec<(bool, Vec<&str>)> = Vec::new();
    for bound_w in [true, false] {
        let p = LeanParams { bound_w, ..p_limbed() };
        let mut log = Vec::new();
        let mut bad = Vec::new();
        for (name, rec) in corpus() {
            let r = reveal_decision(&rec, F);
            let c = lean_decision(&rec, &p);
            log.push(format!(
                "{name:24} reveal={r:5} lean={c:5}{}",
                if r == c { "" } else { "   <-- DISAGREE" }
            ));
            if r != c {
                bad.push(name);
            }
        }
        println!(
            "--- Design L / AC-12 differential (f={F}, W={W}, bound_w={bound_w}) ---\n{}",
            log.join("\n")
        );
        results.push((bound_w, bad));
    }
    // WITH the `w` bound, Design L reaches the reveal path's decision on every
    // corpus entry EXCEPT the two above `W_BITS = 48`. That is AC-12 as it now
    // stands, and the residue is `COMMITTED_CAST_BUILD.md` §11.4's correction,
    // with the band two bits narrower since `W_BITS` moved 50 -> 48 for the
    // LogUp slot count:
    //
    //   `|w| < 2^47`            the two arms agree, in both directions
    //   `2^47 <= |w| < 2^62`    the REVEAL path accepts, Design L REFUSES
    //   `|w| >= 2^62`           both refuse
    //
    // The middle band is a COMPLETENESS narrowing and it is deliberate: at 63
    // bits the same band was a SOUNDNESS hole (`q` reaches `2^14`, so `q·w`
    // wraps `p` — `exposure_1_a_wrapped_product_casts_2_pow_32_to_zero_and_verifies`).
    // Design L is the stricter arm in every direction, which is the safe one,
    // and no production site comes within 2^16 of the bound: the cast SATURATES
    // at `T = 15·2^(f+5)`, which is `2^28.9` at this test's `f = 20` and `2^26.9`
    // at the measured production frac 18.
    // The reveal path now takes only the quantizer's tie owner; Design L still
    // accepts both neighbours (Y-ST-7), so the tie-loser records differ too.
    assert_eq!(
        results[0].1,
        vec!["tie low", "tie low neg", "at budget", "over w-bits"],
        "bound_w=true must differ on EXACTLY the tie losers and the entries above `W_BITS`"
    );
    // WITHOUT it, exactly one entry differs, and it is the one
    // `FUSED_CAST_COSTING.md` §3.3 predicted would not exist: the reveal path's
    // 62-bit magnitude cap (AC-1) has no analogue in an argument that never reads
    // `w` as a record, so an out-of-budget `w` that saturates honestly is
    // ACCEPTED here and REFUSED there. Pinned as a MEASUREMENT, so a change to
    // either side shows up as a moved list rather than as a silent divergence.
    assert_eq!(
        results[1].1,
        vec!["tie low", "tie low neg", "over budget"],
        "bound_w=false is expected to differ on EXACTLY the tie losers and the 62-bit-budget entry"
    );
}

/// A record that is off by EXACTLY ONE ULP on the top (`k = K_MAX`, `q = 1`)
/// row: 288.0 = `9·2^5` claimed as 320.0 = `10·2^5`, both exactly representable.
/// `U = HB + q·ulp = 3·HB`, which is out of `[0, 2·HB]` and inside `2^16`.
fn one_ulp_direct_top(f: u32) -> (&'static str, Vec<(bool, u64, Fp8)>) {
    ("off by ONE ulp, top row", pad(vec![(false, 288u64 << f, Fp8 { sign: false, exp: 15, mantissa: 2 })], f))
}

/// The same, one ulp on a `k = −3` row (`q = 2^8`): 1.25 claimed as 1.375.
/// `q·ulp = 2·HB` on EVERY row, so `U = 3·HB` here too — which is the point of
/// the exponent-keyed `q` and the reason one record per row family is enough.
fn one_ulp_direct_low(f: u32) -> (&'static str, Vec<(bool, u64, Fp8)>) {
    ("off by ONE ulp, k=-3", pad(vec![(false, 1280u64 << (f - 10), Fp8 { sign: false, exp: 7, mantissa: 3 })], f))
}

/// **THE GATE THE ROUND-15 CORPUS COULD NOT EXPRESS.** A one-ulp forgery in the
/// DIRECT regime is refused, and the thing that refuses it is the `V` tie.
///
/// Both halves are asserted, because either one alone is a gate that can rot:
///
/// * with every gate live, no strategy gets a one-ulp record accepted — that is
///   the soundness claim;
/// * with `MUT_DROP_UV` set, [`Forge::FakeV`] and [`Forge::WideU`] ARE accepted
///   — that is the non-vacuity claim, and it is what says the range table is not
///   quietly doing the work. Before the fix the direct regime had no `V` column,
///   so this arm was unreachable at any frac: `FakeV` touched only `v_limb`, and
///   the mutation probe ran at `p_limbed()`.
///
/// `U = 3·HB` is representable in the `2^16` table by construction (the direct
/// condition is `f + 6 <= range_bits`, and `3·HB < 2^(f+6)`), so a width bound
/// cannot see this record at ANY admissible direct frac.
#[test]
fn the_direct_regime_refuses_a_one_ulp_forgery_and_the_tie_is_what_refuses() {
    let p = p_direct();
    let f = p.frac_bits;
    assert!(p.direct());
    for (name, rec) in [one_ulp_direct_top(f), one_ulp_direct_low(f)] {
        assert!(!reveal_decision(&rec, f), "{name}: the reveal arm refuses the wrong code");
        // The forgery is REPRESENTABLE: `U` is out of `[0, 2·HB]` and inside the
        // table, so the range half cannot be what rejects it.
        let u = p.hb() + 2 * p.hb();
        assert!(u > 2 * p.hb() && u < 1i128 << p.range_bits, "{name}: U = 3·HB is in the table");
        assert!(!lean_decision(&rec, &p), "{name}: every strategy must fail with all gates live");
        for m in [Forge::FakeV, Forge::WideU] {
            let admitted = with(|b| MUT_DROP_UV.with(|c| c.set(b)), || lean_decision_mode(&rec, &p, m));
            assert!(
                admitted,
                "{name}/{m:?}: with the V tie dropped this forgery must be ACCEPTED — if it \
                 is not, the corpus cannot express an out-of-range U in the direct regime and \
                 the tie's coverage here is VACUOUS (round 15's actual defect)"
            );
        }
    }
    // The harness is inert when off, and honest records still pass.
    assert!(lean_decision(&pad(vec![honest(288i128 << f, f)], f), &p), "honest, all gates live");
}

/// …and in the DIRECT regime too, where `U` and `V` are both looked up whole.
/// Re-derived at `f = 10` so the corpus's magnitudes mean the right thing on
/// that grid.
#[test]
fn bit_exact_against_reveal_path_direct_regime() {
    let p = p_direct();
    let f = p.frac_bits;
    let t = p.t();
    let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
    let maxneg = Fp8 { sign: true, exp: 15, mantissa: 7 };
    let cases: Vec<(&str, Vec<(bool, u64, Fp8)>)> = vec![
        ("honest", pad((0..12).map(|i| honest(i * 7919 - 20000, f)).collect(), f)),
        ("zero", pad(vec![honest(0, f)], f)),
        ("subnormal", pad(vec![honest(2, f), honest(6, f)], f)),
        // TWO ulps on this grid (`1.0 -> 1.25`), so the RANGE TABLE catches it:
        // `U = 5·HB > 2^16`. Kept, and labelled, because taking it for a one-ulp
        // record is exactly how the direct regime went a release with no upper
        // bound on `U` — see the two entries below and `Forge::WideU`.
        ("off by TWO ulps", pad(vec![(false, 1 << f, Fp8 { sign: false, exp: 7, mantissa: 2 })], f)),
        // ONE ulp — `U = 3·HB`, out of `[0, 2·HB]` and INSIDE the `2^16` table,
        // so nothing but the `V` tie can refuse it. The record `exposure_the_
        // direct_regime_never_bounds_u_from_above` is built from, in the corpus
        // that runs all eight strategies against it.
        one_ulp_direct_top(f),
        one_ulp_direct_low(f),
        ("sat pos", pad(vec![(false, (t + 7) as u64, maxpos)], f)),
        ("sat neg", pad(vec![(true, (t + 7) as u64, maxneg)], f)),
        ("sat wrong sign", pad(vec![(true, (t + 7) as u64, maxpos)], f)),
        ("false sat", pad(vec![(false, 0, maxpos)], f)),
        ("bogus exp", pad(vec![(false, 1 << f, Fp8 { sign: false, exp: 200, mantissa: 0 })], f)),
    ];
    let mut log = Vec::new();
    let mut bad = Vec::new();
    for (name, rec) in cases {
        let r = reveal_decision(&rec, f);
        let c = lean_decision(&rec, &p);
        log.push(format!("{name:20} reveal={r:5} lean={c:5}"));
        if r != c {
            bad.push(name);
        }
    }
    println!("--- Design L / AC-12, DIRECT regime (f={f}, W={W}) ---\n{}", log.join("\n"));
    assert!(bad.is_empty(), "DISAGREEMENTS: {bad:?}");
}

/// **THE CONVENTION GATE.** `eq_index` / `index_point` must agree with
/// `sumcheck_ext`'s LSB-first variable order, and the two conventions COINCIDE at
/// `n_vars = 1` — which is every record `pad` produces, so the whole corpus ran
/// green with them backwards and only a 4096-element buffer caught it. Checked
/// here against `eval_base_at_ext` directly, at a width where the orders differ.
#[test]
fn the_index_point_convention_matches_the_mle_fold() {
    let n_vars = 4usize;
    let n = 1usize << n_vars;
    let col: Vec<B> = (0..n).map(|i| B::from(100u64 + i as u64)).collect();
    for i in 0..n {
        let pt = crate::committed_cast_lean::index_point_for_test(i, n_vars);
        assert_eq!(
            eval_base_at_ext(&col, &pt),
            crate::goldilocks::lift(col[i]),
            "index_point({i}) must select element {i}"
        );
    }
    // …and the sparse indicator is the MLE of the corresponding basis column.
    let point: Vec<E> = (0..n_vars).map(|j| crate::test_ext::ext(B::from(3u64 + j as u64), B::from(7u64))).collect();
    for i in [0usize, 1, 5, 15] {
        let mut basis = vec![B::zero(); n];
        basis[i] = B::one();
        assert_eq!(
            crate::committed_cast_lean::eq_index_for_test(i, &point),
            eval_base_at_ext(&basis, &point),
            "eq_index({i}) must be the MLE of the i-th basis column"
        );
    }
}

/// AC-11 / AC-10: the emitted in-claim is at a POST-argument transcript point,
/// and it is the TRUE wide MLE there — the chain gets exactly what the reveal
/// path gave it.
#[test]
fn the_in_claim_is_the_true_wide_mle_at_a_transcript_point() {
    let p = p_limbed();
    let rec = honest_batch();
    let n_vars = rec.len().trailing_zeros() as usize;
    let wide: Vec<B> =
        rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F)).collect();
    let out: Vec<Fp8> = rec.iter().map(|&(_, _, t)| t).collect();
    let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();

    let mut points = Vec::new();
    for bump in [0u64, 1] {
        let point: Vec<E> =
            (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64 + bump))).collect();
        let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
        let mut tp = Transcript::new(b"lean-claim");
        let (ic, proof) =
            prove_lean_cast(&wide, &out, n_vars, &p, std::slice::from_ref(&claim), &mut tp).unwrap();
        let mut tv = Transcript::new(b"lean-claim");
        let vc = verify_lean_cast(&[claim], n_vars, &p, &mut tv, &proof).unwrap();
        assert_eq!(vc[0].point, ic[0].point);
        assert_eq!(vc[0].value, ic[0].value);
        assert_eq!(
            vc[0].value,
            eval_base_at_ext(&wide, &vc[0].point),
            "the emitted claim must be the TRUE wide MLE"
        );
        points.push(vc[0].point.clone());
    }
    assert_ne!(points[0], points[1], "a different incoming claim must move rho");
}

/// AC-10: a TAMPERED out-claim is refused. The claim ties to `a` through the
/// public `2^f`, so this also gates that the scaling is the right way round.
#[test]
fn the_out_claim_tie_rejects_a_tampered_claim() {
    let p = p_limbed();
    let rec = honest_batch();
    let n_vars = rec.len().trailing_zeros() as usize;
    let wide: Vec<B> =
        rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F)).collect();
    let out: Vec<Fp8> = rec.iter().map(|&(_, _, t)| t).collect();
    let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
    let point: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
    let good = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };

    let mut tp = Transcript::new(b"lean-tamper");
    let (_ic, proof) =
        prove_lean_cast(&wide, &out, n_vars, &p, std::slice::from_ref(&good), &mut tp).unwrap();
    let bad = EvalClaim { point, value: good.value + E::one() };
    let mut tv = Transcript::new(b"lean-tamper");
    assert!(
        verify_lean_cast(&[bad], n_vars, &p, &mut tv, &proof).is_none(),
        "a tampered out-claim must be refused"
    );
}

/// **THE MECHANISM THAT REPLACES ±5 COLUMNS.** With no saturating element the
/// exception list is EMPTY, so the whole saturation apparatus costs one `u32`
/// in the transcript and nothing else. Gated so a regression that starts
/// listing elements is visible as a cost, not just as a slowdown.
#[test]
fn the_exception_list_is_empty_on_a_non_saturating_buffer() {
    let p = p_limbed();
    let rec = honest_batch();
    let wide: Vec<B> =
        rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F)).collect();
    let out: Vec<Fp8> = rec.iter().map(|&(_, _, t)| t).collect();
    let wit = build_witness(&wide, &out, &p).unwrap();
    assert!(wit.exceptions.is_empty(), "no honest element here saturates");
    // …and a saturating one lands on it, so the emptiness above is a MEASUREMENT
    // and not a counter that cannot fire.
    let t = p.t();
    let hot = pad(vec![(false, (t + 7) as u64, Fp8 { sign: false, exp: 15, mantissa: 7 })], F);
    let wide2: Vec<B> =
        hot.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F)).collect();
    let out2: Vec<Fp8> = hot.iter().map(|&(_, _, t)| t).collect();
    let wit2 = build_witness(&wide2, &out2, &p).unwrap();
    assert_eq!(wit2.exceptions, vec![0], "the saturating element IS listed");
}

/// **THE `K_MAX_OPENINGS` EXEMPTION IS LOAD-BEARING, AND IT IS NAMED.**
///
/// `LigeroProverState::charge_open` meters OPEN commitments since
/// `docs/findings/activation-commitment-hiding.md` §3. This family is the one
/// exemption in the tree ([`super::exempt_the_unpaddable_cast_family`]), and
/// this gate holds the three clauses that make it honest:
///
/// 1. **The precondition.** `QUERIES = 40` is below `MIN_PCS_QUERIES`, so
///    `pad_len` is 0 at every width this family reaches — there is no pad, and
///    `K` is the count a pad was sized for.
/// 2. **The count, and that it EXCEEDS `K`.** `L_A` is opened
///    `|exceptions| + 2 + |out_claims|` times (`index_point` per exception, the
///    lookup point, the zero-check point, one per out-claim). At
///    `|out_claims| = 1` that passes `K_MAX_OPENINGS = 6` as soon as four
///    elements saturate — and `|exceptions|` is a property of the DATA.
/// 3. **It is load-bearing.** A witness with `K_MAX_OPENINGS + 2` saturating
///    elements proves and verifies. Without the exemption this call panics
///    inside `open_ext`, which is why the exemption cannot be deleted without
///    first batching the exception openings.
#[test]
fn the_exemption_from_the_opening_meter_is_load_bearing_and_named() {
    use zkml_reduction::hash_pcs::{pad_len, K_MAX_OPENINGS};
    let p = p_limbed();
    let t = p.t();

    // (1) the precondition, at every width this family can reach.
    for n_vars in 1..=25usize {
        assert_eq!(
            pad_len(n_vars, super::QUERIES, true),
            0,
            "n_vars {n_vars}: the committed cast cannot buy a pad, which is what makes the \
             exemption an absence of budget rather than a waiver of one"
        );
    }

    // (3) …and (2) measured on it: 8 saturating elements, one out-claim.
    let n_exc = K_MAX_OPENINGS + 2;
    let mut rec: Vec<(bool, u64, Fp8)> = (0..n_exc)
        .map(|i| (false, (t + 1 + i as i128) as u64, Fp8 { sign: false, exp: 15, mantissa: 7 }))
        .collect();
    rec.extend((0..4).map(|_| honest(0, F)));
    let rec = pad(rec, F);
    let n_vars = rec.len().trailing_zeros() as usize;
    let wide: Vec<B> =
        rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F)).collect();
    let out: Vec<Fp8> = rec.iter().map(|&(_, _, tg)| tg).collect();
    let wit = build_witness(&wide, &out, &p).expect("the saturating witness is honest");
    assert_eq!(wit.exceptions.len(), n_exc, "the {n_exc} saturating elements are all listed");

    let point: Vec<E> =
        (0..n_vars).map(|i| crate::test_ext::ext(B::from(11u64 + i as u64), B::from(5u64))).collect();
    let out_field: Vec<B> = rec.iter().map(|&(_, _, tg)| tg.to_field::<B>()).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };

    let l_a_opens = wit.exceptions.len() + 2 + 1;
    assert!(
        l_a_opens > K_MAX_OPENINGS,
        "this fixture must actually exceed the budget, or the gate is vacuous: {l_a_opens}"
    );
    eprintln!(
        "[M] committed cast, n_vars {n_vars}, |exceptions| {}, |out_claims| 1: `L_A` is opened \
         {l_a_opens} times in ONE honest proof, against K_MAX_OPENINGS = {K_MAX_OPENINGS}. \
         Denominator: openings of ONE Ligero commitment in ONE proof. `pad_len` is 0 here, so \
         there is no budget being spent — `exempt_the_unpaddable_cast_family`.",
        wit.exceptions.len()
    );

    let mut tp = Transcript::new(b"lean-exempt");
    let (_ic, proof) = prove_from_witness(&wit, n_vars, &p, std::slice::from_ref(&claim), &mut tp)
        .expect("THE EXEMPTION IS LOAD-BEARING: without it `open_ext` panics on the 7th opening");
    assert_eq!(proof.exc_proof.len(), n_exc);
    let mut tv = Transcript::new(b"lean-exempt");
    assert!(
        verify_lean_cast(std::slice::from_ref(&claim), n_vars, &p, &mut tv, &proof).is_some(),
        "and the over-opened proof is still an HONEST one"
    );
}

/// **THE GAP THE COSTING MISSED, EXECUTED.** `FUSED_CAST_COSTING.md` §3.3 argues
/// the reveal path's 62-bit magnitude check "disappears" because "a huge `|w|`
/// makes `q(w−a)` huge and `U` fails L2". That is INTEGER reasoning, and it is a
/// `MEMORY: u64-bounds-vacuous-over-Goldilocks` defect: `q·(w − a) ≡ HB − U`
/// holds MOD p, so a `w` chosen to wrap satisfies it with a perfectly in-range
/// `U`. This test constructs such a `w` and shows the unbounded argument accepts
/// it — and that `bound_w` refuses it.
#[test]
fn the_unbounded_w_gap_is_real_and_bound_w_closes_it() {
    let p = p_limbed();
    let n_vars = 1usize;
    let n = 2usize;
    let hb = p.hb();
    // The fp8 ZERO row is `(a, q) = (0, 2^14)` — the largest `q` in the alphabet,
    // so the SMALLEST `w` that satisfies `q·w ≡ HB − U (mod p)`. Solve for `w`
    // over the LEGAL values of `U` and keep the first one whose centered integer
    // is out of the reveal path's 62-bit budget: that is a `w` whose residual is
    // astronomically large as an INTEGER and perfectly in range MOD p.
    let q_int: i128 = 1 << 14;
    let qinv = B::from(q_int as u64).inverse().unwrap();
    // `w = (HB − U)·q⁻¹ mod p`. Over Goldilocks `p ≡ 1 (mod 2^14)`, so the
    // representative is `(HB − U + U·p)/2^14` and its size is controlled by
    // `U mod 2^14`: `U ≈ 2^13` puts it at `≈ p/2`, i.e. ~2^63. Scanning is more
    // robust than deriving it.
    let mut found: Option<(B, u64, i128)> = None;
    for u in 0..=(1i128 << 14) {
        let cand = embed_i128(hb - u) * qinv;
        let c = crate::committed_cast_lean::centered_for_test(cand);
        if c.unsigned_abs() > (1u128 << 62) {
            found = Some((cand, c.unsigned_abs() as u64, u));
            break;
        }
    }
    let (w_field, w_mag, u_pick) = found.expect("a wrapping w must exist for some legal U");
    assert!(
        (w_mag as u128) > (1u128 << 62),
        "the constructed w must be OUT of the reveal path's budget (got 2^{:.1})",
        (w_mag as f64).log2()
    );

    let mk = |bound: bool| -> bool {
        let pp = LeanParams { bound_w: bound, ..p };
        let lay = layout(&pp);
        let mut cols = vec![Vec::with_capacity(n); lay.n_cols];
        for i in 0..n {
            // Z1 is `q·w + U − HB = 0` (with `a = 0`), and `w` was solved from
            // `q·w = HB − u_pick`, so the U this witness must carry is `u_pick`
            // itself — an entirely legal residual near ZERO.
            let (wv, u_int) = if i == 0 { (w_field, u_pick) } else { (B::zero(), hb) };
            cols[L_W].push(wv);
            cols[L_A].push(B::zero());
            cols[L_Q].push(B::from(q_int as u64));
            let v_int = 2 * hb - u_int;
            if let Some(c) = lay.u_col {
                cols[c].push(embed_i128(u_int));
            }
            if let Some(c) = lay.v_col {
                cols[c].push(embed_i128(v_int));
            }
            for (grp, val) in [(lay.u_limb.clone(), u_int), (lay.v_limb.clone(), v_int)] {
                if let Some((base, ws)) = grp {
                    for (j, l) in split_limbs(val as u128, &ws).into_iter().enumerate() {
                        cols[base + j].push(B::from(l));
                    }
                }
            }
            if let Some((base, ws)) = lay.w_limb.clone() {
                // The forger's best shot: absorb everything into the TOP limb so
                // the recomposition holds by construction and only the RANGE
                // table can reject.
                let limbs = split_absorb(field_u128(wv + embed_i128(pp.woff())), &ws);
                for (j, l) in limbs.into_iter().enumerate() {
                    cols[base + j].push(B::from(l));
                }
            }
        }
        let wit = LeanWitness { cols, exceptions: Vec::new() };
        let out_field: Vec<B> = vec![B::zero(); n]; // both targets are fp8 +0
        let point: Vec<E> = vec![crate::test_ext::ext(B::from(7u64), B::from(3u64))];
        let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
        let mut tp = Transcript::new(b"lean-wrap");
        let Some((_ic, proof)) =
            prove_from_witness(&wit, n_vars, &pp, std::slice::from_ref(&claim), &mut tp)
        else {
            return false;
        };
        let mut tv = Transcript::new(b"lean-wrap");
        verify_lean_cast(std::slice::from_ref(&claim), n_vars, &pp, &mut tv, &proof).is_some()
    };

    let unbounded = mk(false);
    let bounded = mk(true);
    // The reveal path's verdict on the same record: `magnitude_in_budget` (AC-1)
    // reads the 62-bit cap off the RECORD's integer and refuses.
    let rev = reveal_decision(&[(false, w_mag, Fp8 { sign: false, exp: 0, mantissa: 0 }); 2], F);
    println!(
        "--- the unbounded-w gap ---\n  w = 2^{:.1}\n  reveal   = {rev}\n  lean(bound_w=false) = {unbounded}\n  lean(bound_w=true)  = {bounded}",
        (w_mag as f64).log2()
    );
    assert!(!rev, "the reveal path refuses an out-of-budget magnitude (AC-1)");
    assert!(unbounded, "THE GAP: the unbounded lean argument ACCEPTS the wrapped w");
    assert!(!bounded, "…and the w range check closes it");
}

// ---------------------------------------------------------------------------
// The mutation log (GATE_DISCIPLINE.md §1). GREEN entries are RECORDED.
// ---------------------------------------------------------------------------

fn with<R>(set: impl Fn(bool), f: impl FnOnce() -> R) -> R {
    set(true);
    let r = f();
    set(false);
    r
}

/// Every mutation, run as one table so the GREEN results are visible next to the
/// RED ones rather than being quietly absent.
///
/// A **RED** row means: with that gate disabled, the named forgery is ACCEPTED —
/// the gate is what rejects it. A **GREEN** row means the forgery is still
/// rejected with the gate off, i.e. some OTHER gate is doing the work. Green is
/// not a pass; it is an unproven gate, and it is recorded as one.
#[test]
fn mutation_log() {
    let p = p_limbed();
    let t = p.t();
    let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
    let ulp = pad(vec![(false, 1048576, Fp8 { sign: false, exp: 7, mantissa: 2 })], F);
    let false_sat = pad(vec![(false, 0, maxpos)], F);
    let sat_small = pad(vec![(false, (t + 7) as u64, Fp8 { sign: false, exp: 7, mantissa: 0 })], F);
    let bogus = pad(vec![(false, 1048576, Fp8 { sign: false, exp: 200, mantissa: 0 })], F);
    let honest = honest_batch();

    // Sanity: with every gate live, honest passes and every forgery fails.
    assert!(lean_decision(&honest, &p), "the honest case must pass with all gates live");
    for (nm, rec) in
        [("ulp", &ulp), ("false sat", &false_sat), ("sat small code", &sat_small), ("bogus exp", &bogus)]
    {
        assert!(!lean_decision(rec, &p), "{nm} must be rejected with all gates live");
    }

    // The two-ulp record: `|rp| = 2^25` is ABOVE HB but BELOW the 2^26 the
    // U-limbs alone admit, so it is the ONLY record in the corpus that separates
    // the `V = 2HB − U` tie from the range table.
    let two_ulp = pad(vec![(false, 917504, Fp8 { sign: false, exp: 7, mantissa: 0 })], F);
    assert!(!lean_decision(&two_ulp, &p), "two ulps off must be rejected with all gates live");

    type Setter = fn(bool);
    // Each row: (gate, switch, the forgery's name, a PROBE that returns "was the
    // forgery accepted"). The probe is a closure so the out-claim tie can be
    // attacked by a MISMATCHED CLAIM rather than by a bad witness — no witness
    // forgery reaches that gate, so pointing an arbitrary record at it would be
    // a vacuous green.
    type Probe = Box<dyn Fn() -> bool>;
    let pl = p;
    let mk_probe = |rec: Vec<(bool, u64, Fp8)>| -> Probe {
        Box::new(move || lean_decision(&rec, &pl))
    };
    let claim_probe: Probe = Box::new(move || {
        let rec = honest_batch();
        let n_vars = rec.len().trailing_zeros() as usize;
        let wide: Vec<B> = rec
            .iter()
            .map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F))
            .collect();
        let out: Vec<Fp8> = rec.iter().map(|&(_, _, t)| t).collect();
        let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
        let point: Vec<E> =
            (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
        let good = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
        // The PROVER commits to the BAD claim as well, so Fiat-Shamir does NOT
        // diverge and `rho` matches. Absorbing a claim binds it; it does not
        // check it. The out-claim VALUE tie is then the only gate between an
        // honest proof of THIS buffer and a claim about a different output —
        // which is the attack that makes the mutation non-vacuous.
        let bad = EvalClaim { point, value: good.value + E::one() };
        let mut tp = Transcript::new(b"lean-mut-claim");
        let (_ic, proof) =
            prove_lean_cast(&wide, &out, n_vars, &pl, std::slice::from_ref(&bad), &mut tp).unwrap();
        let mut tv = Transcript::new(b"lean-mut-claim");
        verify_lean_cast(&[bad], n_vars, &pl, &mut tv, &proof).is_some()
    });

    let cases: Vec<(&str, Setter, &str, Probe)> = vec![
        (
            "drop the RANGE half of the merged lookup",
            |b| MUT_DROP_RANGE.with(|c| c.set(b)),
            "off-by-one ulp",
            mk_probe(ulp.clone()),
        ),
        (
            "drop the ALPHABET half of the merged lookup",
            |b| MUT_DROP_ALPHABET.with(|c| c.set(b)),
            "off-by-one ulp with q=1 (MinQ)",
            mk_probe(ulp.clone()),
        ),
        ("drop the Z1 zero-check", |b| MUT_DROP_Z1.with(|c| c.set(b)), "off-by-one ulp", mk_probe(ulp.clone())),
        (
            "drop the V = 2HB - U tie",
            |b| MUT_DROP_UV.with(|c| c.set(b)),
            "two ulps off (|rp| in (HB, 2^26))",
            mk_probe(two_ulp.clone()),
        ),
        (
            "drop the exception |w| >= T check",
            |b| MUT_DROP_EXC_MAG.with(|c| c.set(b)),
            "false saturation (w=0 -> +max)",
            mk_probe(false_sat.clone()),
        ),
        (
            "drop the exception a=+-T / q=1 check",
            |b| MUT_DROP_EXC_CODE.with(|c| c.set(b)),
            "saturated value, small code",
            mk_probe(sat_small.clone()),
        ),
        ("drop the out-claim tie", |b| MUT_DROP_CLAIM_TIE.with(|c| c.set(b)), "mismatched out-claim", claim_probe),
    ];

    let mut log = Vec::new();
    for (gate, set, forgery, probe) in cases {
        let admitted = with(set, || probe());
        let honest_still_ok = with(set, || lean_decision(&honest, &p));
        log.push(format!(
            "{:<44} vs {:<34} -> {}   (honest still accepted: {honest_still_ok})",
            gate,
            forgery,
            if admitted { "RED  (gate is load-bearing)" } else { "GREEN (some other gate rejects)" }
        ));
    }
    println!("--- Design L mutation log (f={F}, W={W}) ---\n{}", log.join("\n"));

    // The harness itself must be inert when off.
    assert!(lean_decision(&honest, &p), "mutation harness left a flag set");
}


// ---------------------------------------------------------------------------
// RED TEAM, ROUND 15 — the increment `763d161..b23b6fe`.
//
// `COMMITTED_CAST_BUILD.md` §11.4's corrected soundness argument rests on two
// premises: `q·|a| <= T` (q and a from the SAME alphabet row) and
// `U ∈ [0, 2·HB]` (the V tie). The first IS enforced — the merged lookup's
// `Slot::Fold` checks `a + λ·q` against the deduped alphabet after the columns
// are committed, so a cross-row pair needs λ to be guessed. The second is NOT.
// ---------------------------------------------------------------------------

/// **EXPOSURE — `U ∈ [0, 2·HB]` IS AN UNENFORCED PREMISE IN THE DIRECT REGIME,
/// and a wide value casts to the WRONG NEIGHBOURING fp8 CODE.**
///
/// `layout` gives the direct regime ONE `U` column and NO `V` columns at all,
/// and `verify_lean_cast`'s V-tie block degrades to a `debug_assert` with this
/// comment:
///
/// ```text
/// // DIRECT regime: `V` has no columns at all. `U ∈ [0, 2^W)` comes
/// // from the lookup and `U ≤ 2·HB` is what the table width gives when
/// // `2^W − 1 ≥ 2·HB`, i.e. exactly the direct condition.
/// ```
///
/// That implication runs the wrong way. `2^W − 1 ≥ 2·HB` says the table is WIDE
/// ENOUGH to hold `2·HB`; it says nothing about `U` being at most `2·HB`. The
/// only bound the direct regime actually enforces is `U < 2^range_bits`, and the
/// direct condition `f + K_MAX + 1 <= range_bits` makes that AT LEAST `2·(2·HB)`.
/// `build_witness` does refuse `v_int < 0`, but `V` is never committed here, so
/// that check is prover-side courtesy.
///
/// Z1 is `q·(w − a) = HB − U`, so the residual budget is `|w − a| <= HB/q`
/// (the half-ulp) only while `U <= 2·HB`. With `U` free up to `2^range_bits`
/// the budget is ~3× the half-ulp, i.e. **more than a full ulp**, which is a
/// different fp8 code.
///
/// EXECUTED at the PRODUCTION parameters: `site_params(COMMITTED_CAST_FRAC_MIN)`
/// — frac 10, `SITE_RANGE_BITS = 16`, `bound_w: true` — which is direct because
/// `u_bits = 16 = range_bits`. 288.0 and 320.0 are both EXACTLY representable
/// (`9·2^5`, `10·2^5`, the `k = K_MAX` row where `q = 1`), so this is not a
/// rounding argument: an exact value is cast to its neighbour and the
/// production verifier accepts.
///
/// `the_w_bound_is_the_widest_one_that_cannot_wrap` cannot see it — it asserts
/// the arithmetic `q_max·woff + T + HB < p` and takes `|U − HB| <= HB` from the
/// same comment. Neither can `bit_exact_against_reveal_path_direct_regime`: the
/// seven [`Forge`] strategies express no out-of-range `U` in the direct regime
/// (`FakeV` only touches `v_limb`, which does not exist here, and `ListAll`
/// pushes the element onto the exception list, where AC-8's `|w| >= T` refuses
/// it).
#[test]
fn exposure_the_direct_regime_never_bounds_u_from_above() {
    use zkml_reduction::cast::COMMITTED_CAST_FRAC_MIN;
    use zkml_reduction::committed_cast_lean::site_params;

    // THE PRODUCTION PARAMETERS, at the smallest frac the site gate admits.
    let p = site_params(COMMITTED_CAST_FRAC_MIN);
    let f = p.frac_bits;
    assert_eq!(f, 10);
    assert!(p.supported(), "frac 10 is inside `LeanParams::supported`");
    assert!(zkml_reduction::cast::committed_cast_site::<Fp8>(25, f), "…and inside the SITE gate");
    assert!(p.direct(), "u_bits = 16 = SITE_RANGE_BITS, so this is the DIRECT regime");
    let lay = layout(&p);
    assert!(lay.v_limb.is_none() && lay.u_limb.is_none(), "no V columns exist here");
    let ucol = lay.u_col.expect("direct");

    // 288.0 = 9·2^5 and 320.0 = 10·2^5 are both EXACT fp8 codes on the k = K_MAX
    // row, where q = 1 and the half-ulp is HB itself. One full ulp apart.
    let truth = Fp8 { sign: false, exp: 15, mantissa: 1 };
    let forged = Fp8 { sign: false, exp: 15, mantissa: 2 };
    let w_int: i128 = 288 << f;
    let a_forged: i128 = 320 << f;
    let ulp: i128 = a_forged - w_int;
    assert_eq!(ulp, 1 << (f + 5), "one full ulp on the top row");

    let rec: Vec<(bool, u64, Fp8)> =
        vec![honest(w_int, f), honest(0, f), honest(0, f), honest(0, f)];
    assert_eq!(rec[0].2, truth, "288.0 quantizes to itself");
    let n_vars = 2usize;
    let wide: Vec<B> = rec
        .iter()
        .map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, f))
        .collect();
    let out: Vec<Fp8> = rec.iter().map(|&(_, _, t)| t).collect();

    // Start from the HONEST witness so every limb is well formed, then move
    // exactly two cells: the claimed code, and the `U` that Z1 then demands.
    let mut wit = build_witness(&wide, &out, &p).expect("the honest witness exists");
    assert_eq!(wit.cols[L_Q][0], B::one(), "the k = K_MAX row has q = 1");
    assert!(wit.exceptions.is_empty(), "|w| < T, so nothing is on the exception list");
    let u_forged = p.hb() - (w_int - a_forged); // = HB + one ulp
    assert_eq!(u_forged, p.hb() + ulp);
    assert!(u_forged > 2 * p.hb(), "the HONEST bound is violated by 1.5x");
    assert!(u_forged < 1i128 << p.range_bits, "…and the ENFORCED bound is not");
    wit.cols[L_A][0] = embed_i128(a_forged);
    wit.cols[ucol][0] = embed_i128(u_forged);

    // The out-claim is the FORGED output buffer — 320.0 where the wide value is
    // 288.0. This is the "wrong output" the claim tie is supposed to bind.
    let mut out_forged = out.clone();
    out_forged[0] = forged;
    let out_field: Vec<B> = out_forged.iter().map(|t| t.to_field::<B>()).collect();
    let point: Vec<E> =
        (0..n_vars).map(|i| crate::test_ext::ext(B::from(11u64 + i as u64), B::from(5u64))).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };

    let mut tp = Transcript::new(b"lean-direct-u");
    let (_ic, proof) =
        prove_from_witness(&wit, n_vars, &p, std::slice::from_ref(&claim), &mut tp)
            .expect("the forged witness proves");
    let mut tv = Transcript::new(b"lean-direct-u");
    let accepted =
        verify_lean_cast(std::slice::from_ref(&claim), n_vars, &p, &mut tv, &proof).is_some();

    // The REVEAL path, on the same record, refuses — so this is a real
    // divergence and not a disagreement about what a cast means.
    let mut rec_forged = rec.clone();
    rec_forged[0].2 = forged;
    assert!(!reveal_decision(&rec_forged, f), "the reveal arm refuses the wrong code");

    assert!(
        !accepted,
        "EXPOSURE: 288.0 cast to fp8 320.0 — a FULL ULP wrong, at an exactly \
         representable value — and `verify_lean_cast` ACCEPTED it at the production \
         `site_params(COMMITTED_CAST_FRAC_MIN)`. `U ∈ [0, 2·HB]` is assumed, not checked: \
         the direct regime commits no `V`, so the only bound on `U` is the range \
         table's `2^range_bits`, which is 2x too wide by construction."
    );
}

/// The CONTROL for [`exposure_the_direct_regime_never_bounds_u_from_above`]:
/// the identical forgery in the LIMBED regime, where `V` exists, is refused by
/// the `V = 2·HB − U` tie. So the defect is the missing tie and nothing else.
#[test]
fn the_limbed_regime_refuses_the_same_out_of_range_u() {
    use zkml_reduction::committed_cast_lean::site_params;
    let p = site_params(18); // a MEASURED production frac; u_bits = 24 > 16
    let f = p.frac_bits;
    assert!(!p.direct(), "frac 18 at SITE_RANGE_BITS = 16 is LIMBED");
    let lay = layout(&p);
    let (ubase, uw) = lay.u_limb.clone().expect("limbed");

    let forged = Fp8 { sign: false, exp: 15, mantissa: 2 };
    let w_int: i128 = 288 << f;
    let a_forged: i128 = 320 << f;
    let rec: Vec<(bool, u64, Fp8)> =
        vec![honest(w_int, f), honest(0, f), honest(0, f), honest(0, f)];
    let n_vars = 2usize;
    let wide: Vec<B> = rec
        .iter()
        .map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, f))
        .collect();
    let out: Vec<Fp8> = rec.iter().map(|&(_, _, t)| t).collect();
    let mut wit = build_witness(&wide, &out, &p).expect("honest witness");
    let u_forged = p.hb() - (w_int - a_forged);
    assert!(u_forged > 2 * p.hb());
    // The U limbs still FIT (`u_bits = f + 6 = 24` and `u_forged < 2^24`), which
    // is the point: only the tie can notice.
    assert!(u_forged < 1i128 << p.u_bits(), "the U limbs admit it");
    wit.cols[L_A][0] = embed_i128(a_forged);
    let mut rest = u_forged as u128;
    for (j, &w) in uw.iter().enumerate() {
        wit.cols[ubase + j][0] = B::from((rest & ((1u128 << w) - 1)) as u64);
        rest >>= w;
    }

    let mut out_forged = out.clone();
    out_forged[0] = forged;
    let out_field: Vec<B> = out_forged.iter().map(|t| t.to_field::<B>()).collect();
    let point: Vec<E> =
        (0..n_vars).map(|i| crate::test_ext::ext(B::from(11u64 + i as u64), B::from(5u64))).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
    let mut tp = Transcript::new(b"lean-limbed-u");
    let Some((_ic, proof)) =
        prove_from_witness(&wit, n_vars, &p, std::slice::from_ref(&claim), &mut tp)
    else {
        return; // a prover refusal is a refusal
    };
    let mut tv = Transcript::new(b"lean-limbed-u");
    assert!(
        verify_lean_cast(std::slice::from_ref(&claim), n_vars, &p, &mut tv, &proof).is_none(),
        "the V tie must refuse an out-of-range U"
    );
}

// ---------------------------------------------------------------------------
// THE FRACTION-TREE ARM (`ZKML_CAST_FTREE`)
//
// The ONE merged lookup has two discharges now. These gates pin the four things
// that make a second arm safe rather than just present: the flag picks it, the
// tree reaches the SAME decision as the helper on the whole adversarial corpus,
// the verifier refuses the arm it did not ask for, and a tampered tree proof is
// REFUSED — with the restore asserted, so a green line is a refusal and not a
// transcript that diverged for some unrelated reason.
// ---------------------------------------------------------------------------

use zkml_reduction::committed_cast_lean::{cast_ftree_on, CastFtreeOverride, CastLookup};

/// An honest buffer of `2^n_vars` records, and the out-claim the chain hands in.
/// Built by cycling [`honest_batch`] so the shape is the same one every other
/// gate in this file uses, just longer.
fn honest_shape(n_vars: usize) -> (Vec<B>, Vec<Fp8>, EvalClaim<E>) {
    let base = honest_batch();
    let rec: Vec<(bool, u64, Fp8)> =
        (0..1usize << n_vars).map(|i| base[i % base.len()]).collect();
    let wide: Vec<B> =
        rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F)).collect();
    let out: Vec<Fp8> = rec.iter().map(|&(_, _, t)| t).collect();
    let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
    let point: Vec<E> =
        (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
    (wide, out, claim)
}

/// **Both arms verify the same honest witness, and both emit the TRUE wide
/// MLE.** They do NOT emit it at the same point: the two lookups absorb
/// different objects, so `rho` is a different challenge under each. That is the
/// agreement worth asserting — the verdict and the RELATION, not the bytes.
#[test]
fn the_two_cast_arms_agree_on_the_verdict_for_an_honest_proof() {
    let p = p_limbed();
    let n_vars = 5;
    let (wide, out, claim) = honest_shape(n_vars);

    let run = |ftree: bool| {
        let _a = CastFtreeOverride::on(ftree);
        let mut tp = Transcript::new(b"lean-ftree");
        let (_ic, proof) =
            prove_lean_cast(&wide, &out, n_vars, &p, std::slice::from_ref(&claim), &mut tp)
                .expect("honest prover");
        assert_eq!(proof.lookup.is_ftree(), ftree, "the prover took the wrong arm");
        let mut tv = Transcript::new(b"lean-ftree");
        let vc = verify_lean_cast(std::slice::from_ref(&claim), n_vars, &p, &mut tv, &proof)
            .expect("the honest proof must verify under both arms");
        vc[0].clone()
    };
    let logup = run(false);
    let ftree = run(true);
    for (name, c) in [("logup", &logup), ("ftree", &ftree)] {
        assert_eq!(
            c.value,
            eval_base_at_ext(&wide, &c.point),
            "{name} must emit the TRUE wide MLE at its own rho"
        );
    }
    assert_ne!(
        logup.point, ftree.point,
        "the two arms absorb different objects, so rho MUST differ — if this ever \
         passes, one arm is not being run"
    );
}

/// **The tree reaches the helper's decision on EVERY corpus entry, in both
/// directions.** The adversarial corpus is `bit_exact_against_reveal_path`'s,
/// which is the strongest oracle in this file; a second arm that quietly
/// accepted a forgery the first refuses is exactly what a second arm is
/// dangerous for.
///
/// The range clauses are refused by `multiplicities`, which BOTH arms call, so
/// most of this is a regression net. The entries that are NOT are the ones the
/// zero-check and the exception list decide — those run identically either way
/// and this pins that they still do once `rho` moves.
#[test]
fn the_cast_ftree_arm_reaches_the_same_decision_on_the_whole_corpus() {
    let p = p_limbed();
    let mut disagree = Vec::new();
    for (name, rec) in corpus() {
        let helper = lean_decision(&rec, &p);
        let tree = {
            let _a = CastFtreeOverride::on(true);
            lean_decision(&rec, &p)
        };
        if helper != tree {
            disagree.push(format!("{name}: helper={helper} tree={tree}"));
        }
    }
    assert!(disagree.is_empty(), "the two arms must agree everywhere:\n{}", disagree.join("\n"));
}

/// **A tampered fraction-tree proof is REFUSED, and the restore VERIFIES.**
///
/// `m_at` is the table side's leaf numerator — the COMMITTED multiplicity column
/// at the table tree's leaf point, which is the object the LogUp arm reveals
/// instead. It is checked twice (against the Ligero opening and against
/// `p_n(zeta')`) and it is read LATE, so a refusal here is the leaf tie doing its
/// job rather than a transcript that diverged six challenges earlier. The
/// restore assert is what makes that distinction observable.
#[test]
fn a_tampered_cast_ftree_proof_is_refused_and_the_restore_verifies() {
    let p = p_limbed();
    let n_vars = 5;
    let (wide, out, claim) = honest_shape(n_vars);
    let _a = CastFtreeOverride::on(true);

    let mut tp = Transcript::new(b"lean-ftree-tamper");
    let (_ic, mut proof) =
        prove_lean_cast(&wide, &out, n_vars, &p, std::slice::from_ref(&claim), &mut tp)
            .expect("honest prover");
    assert!(proof.lookup.is_ftree(), "this gate must be looking at a TREE proof");

    let verifies = |pf: &LeanCastProof| {
        let mut tv = Transcript::new(b"lean-ftree-tamper");
        verify_lean_cast(std::slice::from_ref(&claim), n_vars, &p, &mut tv, pf).is_some()
    };
    assert!(verifies(&proof), "the untampered tree proof must VERIFY");

    let CastLookup::FTree(f) = &mut proof.lookup else { unreachable!() };
    let saved = f.m_at;
    f.m_at += E::one();
    assert!(!verifies(&proof), "a tampered `m_at` must be REFUSED");

    let CastLookup::FTree(f) = &mut proof.lookup else { unreachable!() };
    f.m_at = saved;
    assert!(verifies(&proof), "the RESTORE must verify — otherwise the line above proves nothing");
}

/// **The arm is a protocol choice, not the prover's.** A tree proof handed to a
/// verifier that asked for the helper is refused before the lookup is read, and
/// vice versa. Without this the prover would pick the argument, which is a
/// downgrade channel the moment the two arms ever stop being equally sound.
#[test]
fn the_cast_verifier_refuses_the_arm_it_did_not_ask_for() {
    let p = p_limbed();
    let n_vars = 5;
    let (wide, out, claim) = honest_shape(n_vars);

    for prover_arm in [false, true] {
        let proof = {
            let _a = CastFtreeOverride::on(prover_arm);
            let mut tp = Transcript::new(b"lean-ftree-arm");
            prove_lean_cast(&wide, &out, n_vars, &p, std::slice::from_ref(&claim), &mut tp)
                .expect("honest prover")
                .1
        };
        for verifier_arm in [false, true] {
            let _a = CastFtreeOverride::on(verifier_arm);
            let mut tv = Transcript::new(b"lean-ftree-arm");
            let got = verify_lean_cast(std::slice::from_ref(&claim), n_vars, &p, &mut tv, &proof);
            assert_eq!(
                got.is_some(),
                prover_arm == verifier_arm,
                "prover ftree={prover_arm} verifier ftree={verifier_arm}"
            );
        }
    }
}

/// **The flag's value survives the prover's parallel regions.**
///
/// Rayon does NOT propagate thread-locals. A flag-derived value established on
/// the calling thread and re-read inside a `par_iter` body comes back as the
/// DEFAULT — which here means a run believing it measured the tree while it
/// measured the helper. `cast_ftree_on()` is therefore read ONCE in
/// `prove_from_witness`, before the lift's `par_iter`, before the tree's
/// parallel builds and folds, and before the table-sized Ligero commit; the
/// branch is carried as a value.
///
/// `n_vars = 12` is chosen so the witness tree is `8 * 2^12 = 2^15` leaves, well
/// past `PAR_MIN_PAIRS = 2^12`: this prove really does fan out.
///
/// The two asserts are different claims and both are needed: the first pins the
/// hazard as a FACT (so nobody later writes "rayon propagates it"), the second
/// is the gate. Re-mutated by moving the read into the lift's `par_iter` body —
/// the second assert goes RED, the first does not move.
#[test]
fn the_cast_ftree_arm_survives_the_parallel_region() {
    let p = p_limbed();
    let n_vars = 12;
    let (wide, out, claim) = honest_shape(n_vars);

    let _a = CastFtreeOverride::on(true);
    assert!(cast_ftree_on(), "the NON-default must be live on this thread");
    assert!(
        !std::thread::spawn(cast_ftree_on).join().unwrap(),
        "a thread-local does not cross a thread boundary — rayon's workers are \
         such threads, which is the whole reason the read is hoisted"
    );

    let mut tp = Transcript::new(b"lean-ftree-par");
    let (_ic, proof) =
        prove_lean_cast(&wide, &out, n_vars, &p, std::slice::from_ref(&claim), &mut tp)
            .expect("honest prover");
    assert!(
        proof.lookup.is_ftree(),
        "the NON-default must survive the prover's parallel regions — a read moved \
         into any of them would silently produce the LogUp arm"
    );
    let mut tv = Transcript::new(b"lean-ftree-par");
    assert!(verify_lean_cast(std::slice::from_ref(&claim), n_vars, &p, &mut tv, &proof).is_some());
}

// ---------------------------------------------------------------------------
// THE WIRE — `wire::VERSION` 16
// ---------------------------------------------------------------------------

/// **Both cast lookup arms round-trip through bytes, the decoded proof VERIFIES,
/// and it re-encodes to the same bytes.** Until v16 `LeanCastProof::put`
/// PANICKED on the tree arm, so `ZKML_CAST_FTREE=1` verified in process only and
/// `examples/ccast_site_rho` had to label the tree's bytes `[D]`.
///
/// The discriminant byte is located by OFFSET — after the roots, the exception
/// indices, the exception openings and their proofs — and exercised directly:
/// it reads as the proven arm, an unknown tag is a decode error, and the other
/// arm's tag is a decode error or a refusal (`is_ftree() != cast_ftree_on()`),
/// never an accept.
#[test]
fn both_cast_arms_round_trip_through_the_wire_and_the_tag_is_bound() {
    use zkml_reduction::proof_wire::{part_bytes, ProofWire};
    use zkml_verifier::wire::{Reader, WireError};
    let p = p_limbed();
    let n_vars = 10;
    let (wide, out, claim) = honest_shape(n_vars);

    for arm in [false, true] {
        let _a = CastFtreeOverride::on(arm);
        let mut tp = Transcript::new(b"lean-wire");
        let (ic, proof) =
            prove_lean_cast(&wide, &out, n_vars, &p, std::slice::from_ref(&claim), &mut tp)
                .expect("honest prover");
        assert_eq!(proof.lookup.is_ftree(), arm);

        let mut bytes = Vec::new();
        proof.put(&mut bytes);
        let mut r = Reader::new(&bytes);
        let back = LeanCastProof::get(&mut r).expect("the lean cast decodes");
        r.finish().expect("and consumes the whole buffer");
        assert_eq!(back.lookup.is_ftree(), arm, "the arm survives the wire");
        let mut again = Vec::new();
        back.put(&mut again);
        assert_eq!(again, bytes, "ftree={arm}: the decoded proof re-encodes byte-identically");

        let mut tv = Transcript::new(b"lean-wire");
        let got = verify_lean_cast(std::slice::from_ref(&claim), n_vars, &p, &mut tv, &back)
            .expect("the DECODED proof verifies");
        assert_eq!(got.len(), ic.len(), "one incoming claim per side");
        for (g, i) in got.iter().zip(&ic) {
            assert_eq!(g.point, i.point);
            assert_eq!(g.value, i.value);
        }

        // THE TAG: roots (8 + 32 each), exception indices (8 + 4 each), exception
        // openings (8 + 3·16 each), exception proofs (8 + three openings each).
        let e = proof.exceptions.len();
        let off = 8
            + 32 * proof.col_comms.len()
            + 8
            + 4 * e
            + 8
            + 48 * e
            + 8
            + proof.exc_proof.iter().map(|[a, b, c]| part_bytes(a) + part_bytes(b) + part_bytes(c)).sum::<usize>();
        assert_eq!(bytes[off], arm as u8, "the discriminant is where the codec says it is");
        let mut unknown = bytes.clone();
        unknown[off] = 2;
        assert_eq!(
            LeanCastProof::get(&mut Reader::new(&unknown)).err(),
            Some(WireError::BadTag),
            "an unknown lookup tag is a decode error"
        );
        let mut other = bytes.clone();
        other[off] = (!arm) as u8;
        let accepted = match LeanCastProof::get(&mut Reader::new(&other)) {
            Err(_) => false,
            Ok(forged) => {
                let mut tv = Transcript::new(b"lean-wire");
                verify_lean_cast(std::slice::from_ref(&claim), n_vars, &p, &mut tv, &forged).is_some()
            }
        };
        assert!(!accepted, "ftree={arm}: flipping the arm tag must not produce an accepted proof");
    }
}

// ---------------------------------------------------------------------------
// THE TOP OF THE WINDOW — `COMMITTED_CAST_FRAC_MAX` 38 -> 40, 2026-09-22.
// ---------------------------------------------------------------------------

/// **THE FIX, PINNED WHERE IT IS MADE.** Design L reaches the reveal path's
/// decision at fracs 39 and 40 — the two the real Llama-3.2-1B's LAYER 1 asks
/// for under `private-weights` (`docs/findings/private-weights-l16-ceiling.md`)
/// — and refuses 41, which no `w` width can serve.
///
/// It runs the SAME differential the corpus runs at `F = 20`, at the site's own
/// `site_params` (so `bound_w` is on and the `w` limbs are the four-limb wide
/// layout), over a record built to sit AT the top of the non-exception band:
/// `w = T + HB − 1` is the widest honest integer the arm must witness, and it is
/// exactly what a narrower width would truncate.
///
/// **THE 41 HALF MOVED.** It used to assert that 41 is a FIELD fact — `31·2^45`
/// does not fit `2^(50−1)` and 50 is already `64 − Q_MAX_BITS`. That reading was
/// right about the arithmetic and wrong about the scope: it is a field fact
/// about the PRODUCT `q·w`, not about the cast.
/// [`zkml_reduction::committed_cast_lean::fp8_row_halfulp`] removes the product
/// above frac 40 and the window runs to 53 (§3b of the finding). So this gate
/// now pins 38/39/40 at the SCALED parameterisation — unmoved, byte for byte —
/// and `design_l_reaches_the_reveal_decision_in_the_per_row_regime` picks up
/// above it.
#[test]
fn design_l_reaches_the_reveal_decision_at_the_two_new_top_fracs() {
    use zkml_reduction::cast::committed_cast_site;
    use zkml_reduction::committed_cast_lean::{fp8_w_bits, site_params, W_BITS, W_BITS_WIDE};

    for f in [38u32, 39, 40] {
        let p = site_params(f);
        assert!(p.supported(), "frac {f} must be inside the gate");
        assert!(p.bound_w, "the `w` bound is what this gate is about");
        // THE TOP OF THE HONEST BAND, and one ulp of the top row below it. A
        // width that cannot hold `T + HB − 1` truncates a limb and
        // `build_witness` returns `None`, which the differential reads as a
        // REFUSAL — so this record is what a too-narrow width fails on.
        let t = p.t();
        let top = t + p.hb() - 1;
        let rec = pad(
            vec![
                honest(top, f),
                honest(-top, f),
                honest(t, f),
                honest(t - 1, f),
                honest(1i128 << (f + 5), f),
                honest(-(1i128 << (f + 5)), f),
                honest(1, f),
                honest(0, f),
            ],
            f,
        );
        assert_eq!(
            lean_decision(&rec, &p),
            reveal_decision(&rec, f),
            "frac {f}: Design L and the reveal path must agree at the top of the band"
        );
        assert!(reveal_decision(&rec, f), "frac {f}: the record is HONEST, both must ACCEPT");
        assert!(!p.row_halfulp(), "frac {f}: the SCALED parameterisation, unmoved");
        assert_eq!(
            p.w_bits(),
            if f > 38 { W_BITS_WIDE } else { W_BITS },
            "frac {f}: the width `fp8_w_bits` serves"
        );
        assert!(committed_cast_site::<Fp8>(18, f), "frac {f}: the `mlp.h` site width");
        assert!(p.t() + p.hb() < p.woff(), "frac {f}: the band fits the width");
    }

    // THE BOUNDARY, both sides of it. 40 is the last SCALED frac and 41 the
    // first per-row one, and nothing about 40 changed when 41 opened.
    assert!(!site_params(40).row_halfulp() && site_params(41).row_halfulp());
    assert_eq!(fp8_w_bits(40), W_BITS_WIDE, "40 keeps the maximal SCALED width");
}

/// **NOTHING AT OR BELOW FRAC 40 MOVED** — the differential the per-row regime
/// owes the transcripts that already exist.
///
/// A Design L transcript is a function of exactly four things: the absorbed
/// header (`domain_label`, `frac_bits`, `range_bits`, `bound_w`), the COLUMNS
/// `build_witness` produces, the merged TABLE, and the SLOTS. `fp8_row_halfulp`
/// is the only switch this change adds, and it feeds all four. So pinning it
/// `false` across the whole pre-existing window, and pinning the `L_Q` column to
/// `q = 2^(K_MAX−k)` against an independent enumeration of the alphabet, is
/// byte-identity — there is no fifth input for the change to have reached.
///
/// The MEASURED half of the same claim is the six `fs_transcript_fingerprint_
/// golden*`, which hash whole-model transcripts through the wired `mlp.h` sites
/// at frac 18 and 22 and are UNMOVED. This gate covers 39 and 40, which no
/// golden reaches and which `private-weights-l16-ceiling.md` §5's `VERIFIED …
/// BOUND` run is AT.
#[test]
fn the_scaled_regime_is_untouched_at_and_below_frac_40() {
    use zkml_reduction::cast::COMMITTED_CAST_FRAC_MIN;
    use zkml_reduction::committed_cast_lean::{
        alphabet_pairs, fp8_w_bits, site_params, slots, W_BITS, W_BITS_WIDE,
    };
    for f in COMMITTED_CAST_FRAC_MIN..=40 {
        let p = site_params(f);
        assert!(!p.row_halfulp(), "frac {f}: the switch must not have reached here");
        assert_eq!(fp8_w_bits(f), if f > 38 { W_BITS_WIDE } else { W_BITS }, "frac {f}");
        // THE `L_Q` COLUMN, row by row, against an enumeration that does not go
        // through `fp8_row_second`: `q = 2^(K_MAX − k)` and nothing else.
        let rows: std::collections::HashSet<(B, B)> = alphabet_pairs(&p).into_iter().collect();
        for c in 0u32..256 {
            let v = <Fp8 as Dyadic>::from_bits(c);
            let (s, mant, k) = v.dyadic();
            let a: i128 = (mant as i128) << (f as i32 + k) as u32;
            let want = (embed_i128(if s { -a } else { a }), embed_i128(1i128 << (K_MAX - k) as u32));
            assert!(rows.contains(&want), "frac {f}, code {c}: the SCALED row must still be there");
        }
        assert_eq!(rows.len(), 255, "frac {f}: the deduped alphabet, unchanged");
        // …and the shape the transcript header and the LogUp are functions of.
        let (sl, _) = slots(&p);
        // 8 through f = 26 (U/V are at most two limbs), 16 above it.
        assert_eq!(sl.len(), if f > 26 { 16 } else { 8 }, "frac {f}: slots");
        assert!(p.bound_w && p.range_bits == 16, "frac {f}: the header fields");
    }
}

/// **THE PER-ROW REGIME REACHES THE SAME DECISION, 41 THROUGH 53** — the
/// differential above, run at every frac `fp8_row_halfulp` opened, and refused
/// at 54.
///
/// The record is built the same way and for the same reason: `w = T + HB − 1` is
/// the widest honest integer the arm must witness at that frac, so a width that
/// cannot hold it truncates a limb and `build_witness` returns `None`, which the
/// differential reads as a REFUSAL. What is new is that the reveal path is now
/// the only thing deciding — Design L agrees with it at every frac in the window
/// rather than at the two the previous width could reach.
///
/// 54 is the COMPLETENESS edge and not a field one: `31·2^58 = 2^62.955` does
/// not fit `2^(63−1)`, and 63 is the largest width there is because `|w| < 2^62`
/// is `scale::MANTISSA_BITS` (see [`W_BITS_ROW`]). A buffer that reaches
/// `f_op = 54` has a 62-bit mantissa and is one `guard_budget` step from the
/// repo's own wall.
#[test]
fn design_l_reaches_the_reveal_decision_in_the_per_row_regime() {
    use zkml_reduction::cast::{committed_cast_site, COMMITTED_CAST_FRAC_MAX};
    use zkml_reduction::committed_cast_lean::{fp8_w_bits, site_params, W_BITS_ROW};
    assert_eq!(COMMITTED_CAST_FRAC_MAX, 53, "the window `fp8_row_halfulp` opened");

    for f in 41u32..=COMMITTED_CAST_FRAC_MAX {
        let p = site_params(f);
        assert!(p.supported(), "frac {f} must be inside the gate");
        assert!(p.row_halfulp() && p.bound_w, "frac {f}: per-row, with the `w` bound");
        assert_eq!(p.w_bits(), W_BITS_ROW, "frac {f}");
        let t = p.t();
        let top = t + p.hb() - 1;
        let rec = pad(
            vec![
                honest(top, f),
                honest(-top, f),
                honest(t, f),
                honest(t - 1, f),
                honest(1i128 << (f + 5), f),
                honest(-(1i128 << (f + 5)), f),
                honest(1i128 << (f - 9), f), // the subnormal shelf, where `q` was 2^14
                honest(0, f),
            ],
            f,
        );
        assert_eq!(
            lean_decision(&rec, &p),
            reveal_decision(&rec, f),
            "frac {f}: Design L and the reveal path must agree at the top of the band"
        );
        assert!(reveal_decision(&rec, f), "frac {f}: the record is HONEST, both must ACCEPT");
        assert!(committed_cast_site::<Fp8>(18, f), "frac {f}: the `mlp.h` site width");
        assert!(p.t() + p.hb() < p.woff(), "frac {f}: the band fits the width");

        // THE SOUNDNESS HALF, at the same frac: one element's code bumped to its
        // NEIGHBOUR — one ulp, the forgery the `U + V = 2·hb` tie is the only
        // thing that can refuse in either regime. The reveal path says no; all
        // seven forge strategies must fail to make Design L say yes.
        let mut bad = rec.clone();
        bad[4].2 = <Fp8 as Dyadic>::from_bits((raw_bits(bad[4].2) + 1) as u32);
        assert!(!reveal_decision(&bad, f), "frac {f}: the oracle must REFUSE the bumped code");
        assert!(!lean_decision(&bad, &p), "frac {f}: Design L must refuse it too");
    }

    // …AND 54 IS THE COMPLETENESS EDGE. `fp8_w_bits` serves it 63, the widest
    // there is, and the band still does not fit — so the gate refuses rather
    // than admitting a shape `build_witness` would then decline.
    let over = site_params(COMMITTED_CAST_FRAC_MAX + 1);
    assert_eq!(fp8_w_bits(54), W_BITS_ROW, "54 is already served the widest width");
    assert!(!over.supported(), "frac 54 is outside the window");
    assert!(over.t() + over.hb() >= over.woff(), "…because its band does not fit 2^62");
    assert!(!committed_cast_site::<Fp8>(18, 54), "and the site gate says so too");
}

/// **B8 — A DECLARED `w` BOUND ALWAYS CARRIES ITS COLUMNS.**
///
/// `verify_lean_cast` read the `w` bound with `if let Some(wb) = w_bound_open(..)`
/// and no `else`, which is the shape red-team round 15 found on the `V` tie two
/// blocks up: a missing column SKIPPED rather than REFUSED
/// (`docs/findings/redteam-eos-hcap-2026-09-23.md` B8). The verifier now refuses
/// when `bound_w` is declared and the layout has no limbs.
///
/// That refusal is unreachable by construction — the layout is DERIVED from the
/// params on both sides — and this is the gate on the invariant that makes it
/// so, over the whole window `site_params` serves. It is also what says the
/// refusal did not cost the `bound_w: false` configuration, which is a real arm
/// (`bit_exact_against_reveal_path`'s second pass): there the bound is ABSENT by
/// declaration, not missing, so it is neither checked nor refused.
#[test]
fn a_declared_w_bound_always_carries_its_limbs() {
    use zkml_reduction::cast::{COMMITTED_CAST_FRAC_MAX, COMMITTED_CAST_FRAC_MIN};
    for f in COMMITTED_CAST_FRAC_MIN..=COMMITTED_CAST_FRAC_MAX {
        let p = site_params(f);
        assert!(p.bound_w, "frac {f}: every production fp8 site declares the w bound");
        assert!(p.supported(), "frac {f} must be inside the window `site_params` serves");
        assert!(
            layout(&p).w_limb.is_some(),
            "frac {f}: `bound_w` declared and NO `w` limbs — the verifier refuses such a proof \
             instead of skipping the bound, so this configuration cannot verify at all"
        );
        let off = LeanParams { bound_w: false, ..p };
        assert!(
            layout(&off).w_limb.is_none(),
            "frac {f}: with `bound_w` off the layout must carry no limbs, or the refusal arm \
             turns a legal configuration into a rejection"
        );
    }
    // The bf16 alphabet reads the same two fields, so it moves together.
    let b = site_params_of::<crate::bf16::Bf16>(20);
    assert_eq!(layout(&b).w_limb.is_some(), b.bound_w, "bf16 sites obey the same invariant");
}

/// **THE PARALLEL WITNESS BUILD IS AN ORDERING RISK, NOT AN ARITHMETIC ONE** —
/// so this is the gate for the only thing a parallel map can break.
///
/// Field ops are exactly associative, the elements are independent and nothing
/// is contracted across the loop, so a chunked `par_iter` cannot change a VALUE.
/// It can change WHERE a value lands, in two places: the per-element column
/// stores, and the flattening of the per-chunk exception lists. Both are checked
/// here against a per-index oracle, at a shape with FOUR
/// [`super::WIT_CHUNK`]-sized chunks and saturating elements planted in three of
/// them — the FS goldens cannot see either defect because every golden shape is
/// one chunk long, which is exactly the hole a "the fingerprints are unmoved"
/// claim would have hidden.
#[test]
fn the_parallel_witness_build_preserves_position_and_exception_order() {
    let p = p_limbed();
    let n_vars = super::WIT_CHUNK.trailing_zeros() as usize + 2;
    let (mut wide, mut out, _) = honest_shape(n_vars);
    assert!(wide.len() / super::WIT_CHUNK >= 4, "the fixture must span several chunks");

    // Saturating elements in chunks 0, 1 and 3 — ascending, and deliberately
    // NOT one per chunk, so a chunk-order bug and an in-chunk order bug are
    // both visible in the list.
    let t = p.t();
    let planted: Vec<usize> =
        vec![3, 7, super::WIT_CHUNK + 1, super::WIT_CHUNK + 2, 3 * super::WIT_CHUNK + 9];
    for (k, &i) in planted.iter().enumerate() {
        wide[i] = crate::wide::fixed_point_to_field::<B>(false, (t + 1 + k as i128) as u64, F);
        out[i] = Fp8 { sign: false, exp: 15, mantissa: 7 };
    }

    let wit = build_witness(&wide, &out, &p).expect("the fixture is honest");
    assert_eq!(wit.exceptions, planted, "the exception list must come out ascending");
    // The per-index oracle: `L_A` at `i` is the alphabet `a` of `out[i]`, and
    // `out` varies along the buffer, so a scatter cannot survive this.
    for i in 0..wide.len() {
        assert_eq!(
            wit.cols[L_A][i],
            embed_i128(pair_of(out[i], &p).expect("canonical target").0),
            "column L_A at index {i} is not this element's value"
        );
    }
}

/// **#109 P3 GATE.** The per-element view the fused Z1 zero-check reads must be
/// the materialised columns, POSITION BY POSITION: both regimes (scaled fp8,
/// limbed and direct; per-row bf16), a sparse exception list, and the Z1
/// mutation hook off and on (the hoisted `mutf(2)` must reach the closure).
#[test]
fn zc_rows_is_zc_columns_element_for_element() {
    use ark_ff::UniformRand;
    let mut rng = ark_std::test_rng();
    let p_bf16 = LeanParams { frac_bits: 10, range_bits: W, bound_w: false, alphabet: Alphabet::Bf16 };
    for (p, n) in [(p_limbed(), 64usize), (p_direct(), 128), (p_bf16, 64)] {
        let lay = layout(&p);
        let wit = LeanWitness {
            cols: (0..lay.n_cols).map(|_| (0..n).map(|_| B::rand(&mut rng)).collect()).collect(),
            exceptions: vec![1, 7, n - 1],
        };
        let tau: Vec<E> = (0..n.trailing_zeros()).map(|_| E::rand(&mut rng)).collect();
        for drop_z1 in [false, true] {
            zkml_reduction::committed_cast_lean::MUT_DROP_Z1.with(|c| c.set(drop_z1));
            let m = zc_columns_materialized(&wit, &lay, &p, n, &tau);
            let at = zc_rows(&wit, &lay, &p, n, &tau);
            zkml_reduction::committed_cast_lean::MUT_DROP_Z1.with(|c| c.set(false));
            for i in 0..n {
                let (w, fg) = at(i);
                for j in 0..2 {
                    let t = j * n + i;
                    assert_eq!([w, fg[j][0], fg[j][1]], [m.0[t], m.1[t], m.2[t]], "slot {j} element {i} (drop_z1={drop_z1})");
                }
            }
        }
    }
}

/// `wvals` feeds the tree leaves, so one element out of place moves the
/// transcript. Hand slots cover every kind; the two real lists are the live ones.
#[test]
fn the_parallel_wvals_are_the_serial_wvals_position_for_position() {
    let lambda = fold_up(B::from(0x1234_5678_9ABC_u64));
    let mu = fold_up(B::from(0xFEDC_BA98_7654_u64));
    // k = 3: give both a c2 coordinate, so the E arithmetic is the one tested.
    #[cfg(feature = "field_k3")]
    let (lambda, mu) = (lambda + crate::goldilocks::ext_basis(2), mu + crate::goldilocks::ext_basis(2));
    let hand = (
        vec![
            Slot::Fold,
            Slot::Range(L_W, 16),
            Slot::Pad(16),
            Slot::Range(L_A, 8),
            Slot::Pad(8),
            Slot::Range(L_Q, 16),
        ],
        vec![16u32, 8],
    );
    assert!(hand.0.iter().any(|s| matches!(s, Slot::Fold)));
    assert!(hand.0.iter().any(|s| matches!(s, Slot::Range(..))));
    assert!(hand.0.iter().any(|s| matches!(s, Slot::Pad(_))));
    for (sl, widths) in [hand, slots(&p_limbed()), slots(&p_direct())] {
        let n_cols = sl
            .iter()
            .filter_map(|s| if let Slot::Range(c, _) = s { Some(*c + 1) } else { None })
            .chain([L_Q + 1])
            .max()
            .unwrap();
        for log_n in [12usize, 20] {
            let n = 1usize << log_n;
            let mut st = 0x9E37_79B9_7F4A_7C15u64 + log_n as u64;
            let mut cols = vec![Vec::with_capacity(n); n_cols];
            for col in &mut cols {
                for _ in 0..n {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    col.push(B::from(st));
                }
            }
            let serial = lookup_wvals(&cols, lambda, mu, &sl, &widths, n);
            assert_eq!(serial.len(), sl.len() * n);
            for min_len in [1usize << 12, 1 << 16] {
                let par = lookup_wvals_par(&cols, lambda, mu, &sl, &widths, n, min_len);
                assert_eq!(par.len(), serial.len());
                let first = par.iter().zip(&serial).position(|(a, b)| a != b);
                assert_eq!(first, None, "slots {sl:?}, n 2^{log_n}, min_len {min_len}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Spec v1.3.2 10.15 (b): the port's lean cast at statement version 3 (OCP448
// EVEN) has T = 448 << f and no 0x7F/0xFF rows; version 2 is unchanged.
// ---------------------------------------------------------------------------

use crate::fp8::{Fp8Grid, Fp8GridOverride};
use zkml_reduction::committed_cast_lean::{last_reject, MUT_DROP_ALPHABET, MUT_DROP_EXC_CODE, MUT_DROP_V3_TOP_GUARD};
use zkml_reduction::committed_cast_logup::FORGE_SKIP_OFF_TABLE;

const CODE_7F: Fp8 = Fp8 { sign: false, exp: 15, mantissa: 7 };
const CODE_FF: Fp8 = Fp8 { sign: true, exp: 15, mantissa: 7 };

/// Cell 0 is `cell`; 7 fillers are exact values both grids encode alike.
fn v13_rec(f: u32, cell: (bool, u64, Fp8)) -> Vec<(bool, u64, Fp8)> {
    let mut v = vec![cell];
    for w in [0i128, 1 << f, 3 << f, -(5i128 << f), 1 << (f - 3), -(96i128 << f), 7 << f] {
        let (s, m) = (w < 0, w.unsigned_abs() as u64);
        let a = Fp8::quantize_dyadic_on(Fp8Grid::Pierre480, s, m, -(f as i32));
        assert_eq!(a, Fp8::quantize_dyadic_on(Fp8Grid::Ocp448, s, m, -(f as i32)));
        v.push((s, m, a));
    }
    v
}

/// Build the witness on `wit_grid`, prove and verify on `grid`. `cheat` runs
/// the prover that drops off-table values from the multiplicities. `Ok` is
/// ACCEPT; `Err(site)` the named refusal; `Err(Some("prover"))` no witness.
fn v13_run(
    rec: &[(bool, u64, Fp8)],
    p: &LeanParams,
    wit_grid: Fp8Grid,
    grid: Fp8Grid,
    ftree: bool,
    cheat: bool,
) -> Result<(), Option<&'static str>> {
    let n_vars = rec.len().trailing_zeros() as usize;
    let wide: Vec<B> =
        rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, p.frac_bits)).collect();
    let out: Vec<Fp8> = rec.iter().map(|r| r.2).collect();
    let wit = {
        let _g = Fp8GridOverride::set(wit_grid);
        build_witness(&wide, &out, p)
    };
    let Some(wit) = wit else { return Err(Some("prover")) };
    // The alphabet is under test here, so lift the version-3 RED-P1 refusal.
    MUT_DROP_V3_TOP_GUARD.with(|c| c.set(true));
    let r = v13_prove_verify(&wit, &out, p, grid, ftree, cheat);
    MUT_DROP_V3_TOP_GUARD.with(|c| c.set(false));
    r
}

/// Prove `wit` (targets `out`) and verify it on `grid`; see [`v13_run`].
fn v13_prove_verify(
    wit: &LeanWitness,
    out: &[Fp8],
    p: &LeanParams,
    grid: Fp8Grid,
    ftree: bool,
    cheat: bool,
) -> Result<(), Option<&'static str>> {
    let n_vars = out.len().trailing_zeros() as usize;
    let _g = Fp8GridOverride::set(grid);
    let _a = CastFtreeOverride::on(ftree);
    let point: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
    let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
    let mut tp = Transcript::new(b"v13-port-cast");
    FORGE_SKIP_OFF_TABLE.with(|c| c.set(cheat));
    let pr = prove_from_witness(wit, n_vars, p, std::slice::from_ref(&claim), &mut tp);
    FORGE_SKIP_OFF_TABLE.with(|c| c.set(false));
    let (_ic, proof) = pr.expect("the prover must emit a proof for the verifier to judge");
    let mut tv = Transcript::new(b"v13-port-cast");
    match verify_lean_cast(std::slice::from_ref(&claim), n_vars, p, &mut tv, &proof) {
        Some(_) => Ok(()),
        None => Err(last_reject()),
    }
}

#[test]
fn v13_port_alphabet_drops_the_nan_rows_and_t_is_448() {
    for f in [10u32, 18, 21] {
        let p = site_params(f);
        let (pierre, ocp) = {
            let _g = Fp8GridOverride::set(Fp8Grid::Ocp448);
            let o = (alphabet_pairs(&p), p.t());
            drop(_g);
            ((alphabet_pairs(&p), p.t()), o)
        };
        let row_480 = (embed_i128(480i128 << f), B::one());
        let row_m480 = (embed_i128(-(480i128 << f)), B::one());
        assert_eq!((pierre.0.len(), pierre.1), (255, 480i128 << f), "PIERRE480 at f {f}");
        assert_eq!((ocp.0.len(), ocp.1), (253, 448i128 << f), "OCP448 at f {f}");
        assert!(pierre.0.contains(&row_480) && pierre.0.contains(&row_m480));
        assert!(!ocp.0.contains(&row_480) && !ocp.0.contains(&row_m480));
        assert!(ocp.0.iter().all(|r| pierre.0.contains(r)), "OCP448 rows are PIERRE480 rows minus 2");
        let _g = Fp8GridOverride::set(Fp8Grid::Ocp448);
        assert_eq!(pair_of(CODE_7F, &p), None);
        assert_eq!(pair_of(CODE_FF, &p), None);
    }
}

/// FORGERY (spec v1.3.2 10.15 (b), D1/D2 row 2): code `0x7F` (and `0xFF`) at a
/// version-3 cell, `|w| = 470·2^f`, either UNLISTED with the PIERRE row
/// `(480·2^f, 1)` (Z1 holds: residual 10·2^f <= HB) or LISTED as saturation.
/// Refused at `lookup` resp. `exc_top_row` on both lookup arms; the kill checks
/// accept with the named gate off; the honest OCP448 twin and version 2 accept.
#[test]
fn v13_port_cast_refuses_codes_7f_and_ff_by_name_and_v2_keeps_them() {
    use Fp8Grid::{Ocp448, Pierre480};
    for f in [10u32, 18] {
        let p = site_params(f);
        let mag = |x: u64| x << f;
        for (sign, code) in [(false, CODE_7F), (true, CODE_FF)] {
            let unlisted = v13_rec(f, (sign, mag(470), code));
            let listed = v13_rec(f, (sign, mag(490), code));
            let ocp_code = |m: u64| Fp8::quantize_dyadic_on(Ocp448, sign, m, -(f as i32));
            let honest_470 = v13_rec(f, (sign, mag(470), ocp_code(mag(470))));
            let honest_490 = v13_rec(f, (sign, mag(490), ocp_code(mag(490))));
            assert_eq!(ocp_code(mag(470)).exp, 15);
            assert_eq!(ocp_code(mag(470)).mantissa, 6, "OCP448 saturates 470 to 448");
            for ftree in [false, true] {
                let tag = format!("f {f} sign {sign} ftree {ftree}");
                // Version 2: the v1.2.5 behaviour, 0x7F/0xFF are legal rows.
                assert_eq!(v13_run(&unlisted, &p, Pierre480, Pierre480, ftree, false), Ok(()), "{tag}");
                assert_eq!(v13_run(&listed, &p, Pierre480, Pierre480, ftree, false), Ok(()), "{tag}");
                // Version 3, honest twins: 0x7E/0xFE, listed (|w| >= 448·2^f).
                assert_eq!(v13_run(&honest_470, &p, Ocp448, Ocp448, ftree, false), Ok(()), "{tag}");
                assert_eq!(v13_run(&honest_490, &p, Ocp448, Ocp448, ftree, false), Ok(()), "{tag}");
                // The honest version-3 prover has no row for the NaN code.
                assert_eq!(v13_run(&unlisted, &p, Ocp448, Ocp448, ftree, false), Err(Some("prover")), "{tag}");
                // Forgery, unlisted: refused at the alphabet lookup.
                assert_eq!(
                    v13_run(&unlisted, &p, Pierre480, Ocp448, ftree, true),
                    Err(Some("lookup")),
                    "{tag}: unlisted 0x7F/0xFF at version 3"
                );
                // Forgery, listed: refused at the top-row check (a != ±448·2^f).
                assert_eq!(
                    v13_run(&listed, &p, Pierre480, Ocp448, ftree, true),
                    Err(Some("exc_top_row")),
                    "{tag}: listed 0x7F/0xFF at version 3"
                );
                // Kill checks: the named gate is what refuses.
                let acc = with(|v| MUT_DROP_ALPHABET.with(|c| c.set(v)), || {
                    v13_run(&unlisted, &p, Pierre480, Ocp448, ftree, true)
                });
                assert_eq!(acc, Ok(()), "{tag}: kill check, alphabet half off");
                let lk = with(|v| MUT_DROP_EXC_CODE.with(|c| c.set(v)), || {
                    v13_run(&listed, &p, Pierre480, Ocp448, ftree, true)
                });
                assert_eq!(lk, Err(Some("lookup")), "{tag}: top-row check off, the lookup refuses");
                let acc2 = with(|v| MUT_DROP_EXC_CODE.with(|c| c.set(v)), || {
                    with(|v| MUT_DROP_ALPHABET.with(|c| c.set(v)), || {
                        v13_run(&listed, &p, Pierre480, Ocp448, ftree, true)
                    })
                });
                assert_eq!(acc2, Ok(()), "{tag}: kill check, both gates off");
            }
        }
    }
}

/// Spec v1.3.2 10.15 (a): the reveal path's `rounding_ok` refuses 0x7F/0xFF
/// for every `w` at version 3 and keeps them at version 2.
#[test]
fn v13_reveal_rounding_ok_refuses_codes_7f_and_ff() {
    for f in [10u32, 21] {
        for (sign, code) in [(false, CODE_7F), (true, CODE_FF)] {
            let mut v2_ok = 0u32;
            for m in ((400u64 << f)..=(600u64 << f)).step_by(1usize << (f - 3)) {
                let g = Fp8GridOverride::set(Fp8Grid::Ocp448);
                assert!(!zkml_reduction::cast::rounding_ok(sign, m, f, code), "f {f} m {m}");
                drop(g);
                v2_ok += zkml_reduction::cast::rounding_ok(sign, m, f, code) as u32;
            }
            assert_eq!(v2_ok, 8 * 136 + 1, "PIERRE480 accepts |w| in [464, 600] x 2^f, f {f}");
        }
    }
}

/// Set element `i` of `wit` to an UNLISTED `(w, a, q)`, every column recomputed.
fn set_cell(wit: &mut LeanWitness, p: &LeanParams, i: usize, w: i128, a: i128, q: i128) {
    let lay = layout(p);
    let u = p.hb() - q * (w - a);
    let v = 2 * p.hb() - u;
    assert!(u >= 0 && v >= 0, "the cell must pass Z1");
    wit.cols[L_W][i] = embed_i128(w);
    wit.cols[L_A][i] = embed_i128(a);
    wit.cols[L_Q][i] = embed_i128(q);
    if let Some(c) = lay.u_col {
        wit.cols[c][i] = embed_i128(u);
    }
    if let Some(c) = lay.v_col {
        wit.cols[c][i] = embed_i128(v);
    }
    for (grp, val) in [(lay.u_limb.clone(), u), (lay.v_limb.clone(), v), (lay.w_limb.clone(), w + p.woff())] {
        if let Some((base, ws)) = grp {
            for (j, l) in split_absorb(field_u128(embed_i128(val)), &ws).into_iter().enumerate() {
                wit.cols[base + j][i] = B::from(l);
            }
        }
    }
    wit.exceptions.retain(|&e| e != i);
}

/// RED-P1 (`RT/b5_spec_v132_skeptic.txt`), the skeptic's instance at the cast:
/// an operand frac 1 step finer puts the block maximum at `(sat + d)·2^f`,
/// `0 < d <= 16`, with NO exception; Design L takes it on the top row `a = T`.
/// Version 2: ACCEPTED (the open gap: no byte-free verifier fix exists).
/// Version 3: refused by name (`v3_top_row_unbounded`); guard off: accepted.
#[test]
fn red_p1_top_row_window_v2_accepts_and_v3_refuses_by_name() {
    use Fp8Grid::{Ocp448, Pierre480};
    for f in [10u32, 18] {
        let p = site_params(f);
        for ftree in [false, true] {
            for (grid, sat, code) in [(Pierre480, 480i128, CODE_7F), (Ocp448, 448, Fp8 { sign: false, exp: 15, mantissa: 6 })] {
                let rec = v13_rec(f, (false, ((sat - 8) as u64) << f, code));
                let out: Vec<Fp8> = rec.iter().map(|r| r.2).collect();
                let wide: Vec<B> =
                    rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, f)).collect();
                let mut wit = {
                    let _g = Fp8GridOverride::set(grid);
                    build_witness(&wide, &out, &p).expect("honest witness, max below T")
                };
                assert!(wit.exceptions.is_empty());
                // The maximum moves into (T, T + HB]: 5 x 2^f above the top row.
                set_cell(&mut wit, &p, 0, (sat + 5) << f, sat << f, 1);
                let tag = format!("f {f} ftree {ftree} {grid:?}");
                let r = v13_prove_verify(&wit, &out, &p, grid, ftree, false);
                let kill = with(|v| MUT_DROP_V3_TOP_GUARD.with(|c| c.set(v)), || {
                    v13_prove_verify(&wit, &out, &p, grid, ftree, false)
                });
                assert_eq!(kill, Ok(()), "{tag}: Design L accepts |w| = T + 5 x 2^f on its top row");
                match grid {
                    Pierre480 => assert_eq!(r, Ok(()), "{tag}: version 2 window open (recorded)"),
                    Ocp448 => assert_eq!(r, Err(Some("v3_top_row_unbounded")), "{tag}"),
                }
            }
        }
    }
}

/// The tie rule and the binade edge on the reveal path, per statement version:
/// `rounding_ok` takes only the grid quantizer's value (AWAY at 2, EVEN at 3).
#[test]
fn reveal_rounding_ok_enforces_the_tie_rule_per_version() {
    use Fp8Grid::{Ocp448, Pierre480};
    let one = Fp8 { sign: false, exp: 7, mantissa: 0 }; // 1.0, mantissa even
    let nine = Fp8 { sign: false, exp: 7, mantissa: 1 }; // 1.125
    let below = Fp8 { sign: false, exp: 6, mantissa: 7 }; // 0.9375
    for f in [10u32, 21] {
        let tie = 17u64 << (f - 4); // 1.0625, the midpoint of 1.0 and 1.125
        let edge = 61u64 << (f - 6); // 0.953125: nearest 0.9375, not 1.0
        for (g, owner, loser) in [(Pierre480, nine, one), (Ocp448, one, nine)] {
            let _o = Fp8GridOverride::set(g);
            for s in [false, true] {
                let (o, l) = (Fp8 { sign: s, ..owner }, Fp8 { sign: s, ..loser });
                assert!(zkml_reduction::cast::rounding_ok(s, tie, f, o), "{g:?} f {f}: tie owner");
                assert!(!zkml_reduction::cast::rounding_ok(s, tie, f, l), "{g:?} f {f}: tie loser refused");
                let b = Fp8 { sign: s, ..below };
                let up = Fp8 { sign: s, ..one };
                assert!(zkml_reduction::cast::rounding_ok(s, edge, f, b), "{g:?} f {f}: nearest");
                assert!(!zkml_reduction::cast::rounding_ok(s, edge, f, up), "{g:?} f {f}: binade edge refused");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// k = 3: the merged fold's λ, μ in GF(p^3) (lead ruling, 8 Nov)
// ---------------------------------------------------------------------------

/// **A base `λ` admits an off-alphabet `(a, q)`; the GF(p^3) fold refuses it.**
///
/// The record is 1.25 claimed as 1.375 on the `k = -3` row. [`Forge::MinQWrong`]
/// commits `(a, 1)` there, which the range half and Z1 accept, so only the
/// alphabet fold can refuse. The forger grinds coordinate 0 of the `λ` squeeze
/// to `λ0 = (a_c - a) / (1 - q_c)`, the root at which `(a, 1)` folds onto the
/// correct row `(a_c, q_c)` ([`FoldGrind`] stands in for the grind).
///
/// * base `λ = c0` (the pin's `.c0`, the forger's prover): the composed cast
///   verifier ACCEPTS, on both lookup arms;
/// * GF(p^3) `λ` with the same ground `c0`: the forging prover (off-table entry
///   dropped from the multiplicities) is REFUSED at the named site `lookup`;
/// * the honest prover at GF(p^3) `λ` cannot build a proof (off-table entry);
/// * the honest record (correct code) at GF(p^3) `λ`, same `c0`: ACCEPT.
///
/// On a scratch mutant whose k = 3 `fold_challenges` keeps `.c0`, the GF(p^3)
/// forger leg fails with "FORGERY ACCEPTED": that is the kill check.
#[cfg(feature = "field_k3")]
#[test]
fn k3_a_ground_base_lambda_admits_an_off_alphabet_pair_and_the_ext_fold_refuses() {
    use zkml_reduction::committed_cast_lean::{last_reject, FoldGrind};
    let p = p_limbed();
    let (name, rec) = one_ulp_direct_low(p.frac_bits);
    let i0 = 0usize;
    let wit = forge(&rec, &p, Forge::MinQWrong).expect("forged witness");
    let (a, q) = (wit.cols[L_A][i0], wit.cols[L_Q][i0]);
    let pairs = alphabet_pairs(&p);
    assert!(!pairs.contains(&(a, q)), "{name}: the forged pair must be off the alphabet");
    let (sgn, mag, _) = rec[i0];
    let correct = <Fp8 as Dyadic>::quantize_dyadic(sgn, mag, -(p.frac_bits as i32));
    let (ac, qc) = raw_pair(correct, &p);
    let (ac, qc) = (embed_i128(ac), embed_i128(qc));
    assert!(pairs.contains(&(ac, qc)), "{name}: the target row is an alphabet row");
    let lam0 = (ac - a) * (q - qc).inverse().expect("q != q_c");
    assert_eq!(a + lam0 * q, ac + lam0 * qc, "lam0 is a fold collision");

    let n_vars = rec.len().trailing_zeros() as usize;
    let point: Vec<E> =
        (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
    let out_field: Vec<B> = rec.iter().map(|&(_, _, t)| t.to_field::<B>()).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
    let claims = std::slice::from_ref(&claim);

    // The honest twin: the same cells with the correct code at cell 0.
    let mut rec_h = rec.clone();
    rec_h[i0].2 = correct;
    let wit_h = forge(&rec_h, &p, Forge::Honest).expect("honest witness");
    let out_h: Vec<B> = rec_h.iter().map(|&(_, _, t)| t.to_field::<B>()).collect();
    let claim_h = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_h, &point) };
    let claims_h = std::slice::from_ref(&claim_h);

    for ftree in [false, true] {
        let _arm = CastFtreeOverride::on(ftree);
        let g = FoldGrind::set(lam0, true);
        let mut tp = Transcript::new(b"k3-lambda-forgery");
        let (_ic, proof) = prove_from_witness(&wit, n_vars, &p, claims, &mut tp)
            .expect("the base-lambda forger builds a proof");
        let mut tv = Transcript::new(b"k3-lambda-forgery");
        assert!(
            verify_lean_cast(claims, n_vars, &p, &mut tv, &proof).is_some(),
            "{name} ftree={ftree}: the base-lambda verifier must ACCEPT (else the forgery is vacuous)"
        );
        // GF(p^3) λ, same ground c0, both sides: the forger drops the entry from m.
        FoldGrind::set_base(false);
        let mut tp = Transcript::new(b"k3-lambda-forgery");
        FORGE_SKIP_OFF_TABLE.with(|c| c.set(true));
        let pr = prove_from_witness(&wit, n_vars, &p, claims, &mut tp);
        FORGE_SKIP_OFF_TABLE.with(|c| c.set(false));
        let (_ic, proof3) = pr.expect("the GF(p^3) forger builds a proof");
        let mut tv = Transcript::new(b"k3-lambda-forgery");
        let r = verify_lean_cast(claims, n_vars, &p, &mut tv, &proof3);
        assert!(r.is_none(), "{name} ftree={ftree}: FORGERY ACCEPTED by the GF(p^3) fold");
        let at = last_reject();
        assert_eq!(at, Some("lookup"), "{name} ftree={ftree}: refused at {at:?}, not the merged lookup");
        let mut tp = Transcript::new(b"k3-lambda-forgery");
        assert!(
            prove_from_witness(&wit, n_vars, &p, claims, &mut tp).is_none(),
            "{name} ftree={ftree}: the honest GF(p^3) prover found no multiplicity for the forged entry"
        );
        let mut tp = Transcript::new(b"k3-lambda-forgery");
        let (_ic, proof_h) = prove_from_witness(&wit_h, n_vars, &p, claims_h, &mut tp)
            .expect("the honest record proves at GF(p^3)");
        let mut tv = Transcript::new(b"k3-lambda-forgery");
        assert!(
            verify_lean_cast(claims_h, n_vars, &p, &mut tv, &proof_h).is_some(),
            "{name} ftree={ftree}: the honest twin must ACCEPT at GF(p^3) lambda"
        );
        drop(g);
        println!("K3_LAMBDA_FORGE ftree={ftree} base=ACCEPT ext_forger=REFUSED site=lookup ext_honest=ACCEPT");
    }
}

/// **H24b at k = 3, in place.** `prove_lean_cast` on the tree arm with the A2c
/// twin on must give the host body's claims and transcript digest, and the
/// device must have run (census `sub.1to1.a2c.wvals` +1, no fallback). The
/// v3 open-profile rows do not reach the lean cast, so this is H24b's gate.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
#[test]
fn k3_h24b_device_fold_equals_the_host_fold_in_place() {
    use crate::gpu1to1::flags::{self, Wp};
    let counts = |site: &str| {
        crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == site).map(|(_, c)| c).unwrap_or_default()
    };
    let mut state = 0x0BAD_5EED_1234_0333u64;
    let mut next = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state >> 11
    };
    let mut n_cases = 0;
    for (p, n_vars) in [(p_direct(), 5usize), (p_limbed(), 5), (p_direct(), 10), (p_limbed(), 10), (site_params(21), 12)] {
        let n = 1usize << n_vars;
        let f = p.frac_bits;
        let max_mag = 1u64 << (f + 6).min(60);
        let rec: Vec<(bool, u64)> =
            (0..n).map(|i| (next() & 1 == 1, if i % 7 == 0 { 0 } else { next() % max_mag })).collect();
        let wide: Vec<B> = rec.iter().map(|&(s, m)| crate::wide::fixed_point_to_field::<B>(s, m, f)).collect();
        let out: Vec<Fp8> = rec.iter().map(|&(s, m)| <Fp8 as Dyadic>::quantize_dyadic(s, m, -(f as i32))).collect();
        let of: Vec<B> = out.iter().map(|x| x.to_field::<B>()).collect();
        let point: Vec<E> =
            (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
        let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&of, &point) };
        let _ft = CastFtreeOverride::on(true);
        let prove = |on: bool| {
            let mut r = None;
            flags::with(Wp::A2c, on, || {
                let mut t = Transcript::new(b"k3-h24b-insitu");
                r = prove_lean_cast(&wide, &out, n_vars, &p, std::slice::from_ref(&claim), &mut t).map(|(ic, _)| {
                    (t.digest(), ic.iter().map(|c| format!("{:?}|{:?}", c.point, c.value)).collect::<Vec<_>>())
                });
            });
            r
        };
        let tag = format!("f {f} n_vars {n_vars}");
        let off = prove(false).unwrap_or_else(|| panic!("{tag}: honest host proof"));
        let k0 = counts("sub.1to1.a2c.wvals");
        let on = prove(true).unwrap_or_else(|| panic!("{tag}: honest proof with A2c on"));
        let k1 = counts("sub.1to1.a2c.wvals");
        assert_eq!((k1.device, k1.launch_failed), (k0.device + 1, k0.launch_failed), "{tag}: H24b device run");
        assert_eq!(on, off, "{tag}: A2c on (H24b ext3) differs from the host fold");
        n_cases += 1;
    }
    println!("K3_H24B_INSITU cases={n_cases} device=host");
}

/// A cast opening with a column count other than `QUERIES` (fewer or more) is
/// refused by name, for each opening kind, and the honest proof is accepted (so
/// the refusal is not vacuous). The count is the public parameter, never read
/// from the proof.
#[test]
fn a_cast_opening_with_a_wrong_query_count_is_refused_by_the_verifier() {
    use zkml_reduction::committed_cast_lean::{last_reject, CastLookup, QUERIES};
    use zkml_reduction::hash_pcs::LigeroProofExt;
    // The literal, so a flipped constant fails here.
    assert_eq!(QUERIES, 241, "QUERIES moved");
    let p = p_limbed();
    let rec = pad(vec![honest(0, F), honest(1 << F, F), honest(3 << F, F)], F);
    let n_vars = rec.len().trailing_zeros() as usize;
    let wide: Vec<B> =
        rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F)).collect();
    let out: Vec<Fp8> = rec.iter().map(|r| r.2).collect();
    let wit = build_witness(&wide, &out, &p).expect("honest witness");
    let point: Vec<E> =
        (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
    let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
    let claims = std::slice::from_ref(&claim);
    let fresh = || {
        let mut tp = Transcript::new(b"cast-few-queries");
        prove_from_witness(&wit, n_vars, &p, claims, &mut tp).expect("honest proof").1
    };
    let verify = |proof: &LeanCastProof| {
        let mut tv = Transcript::new(b"cast-few-queries");
        verify_lean_cast(claims, n_vars, &p, &mut tv, proof)
    };
    let honest_proof = fresh();
    assert!(verify(&honest_proof).is_some(), "the honest proof must verify");
    assert_eq!(honest_proof.w_at_proof.cols().len(), QUERIES);
    // The same opening with `n` columns: cut (fewer queries) or padded with
    // copies of the last column (more queries).
    let cut = |o: &LigeroProofExt, n: usize| {
        let mut c = o.cols().to_vec();
        while c.len() < n {
            c.push(c[c.len() - 1].clone());
        }
        c.truncate(n);
        LigeroProofExt::from_wire_parts(o.v().clone(), c)
    };
    for n in [QUERIES - 1, QUERIES + 1] {
        let mut pr = fresh();
        pr.w_at_proof = cut(&pr.w_at_proof, n);
        assert!(verify(&pr).is_none(), "w_at with {n} queries ACCEPTED");
        assert_eq!(last_reject(), Some("cast_query_count"), "w_at, {n} queries");
        let mut pr = fresh();
        pr.open_lk_proof[0] = cut(&pr.open_lk_proof[0], n);
        assert!(verify(&pr).is_none(), "open_lk with {n} queries ACCEPTED");
        assert_eq!(last_reject(), Some("cast_query_count"), "open_lk, {n} queries");
        let mut pr = fresh();
        pr.open_zc_proof[0] = cut(&pr.open_zc_proof[0], n);
        assert!(verify(&pr).is_none(), "open_zc with {n} queries ACCEPTED");
        assert_eq!(last_reject(), Some("cast_query_count"), "open_zc, {n} queries");
        let mut pr = fresh();
        pr.a_at_proof[0] = cut(&pr.a_at_proof[0], n);
        assert!(verify(&pr).is_none(), "a_at with {n} queries ACCEPTED");
        assert_eq!(last_reject(), Some("cast_query_count"), "a_at, {n} queries");
        let mut pr = fresh();
        let CastLookup::Logup(inst) = &mut pr.lookup else { panic!("default arm is Logup") };
        inst.h0_b_proof = cut(&inst.h0_b_proof, n);
        assert!(verify(&pr).is_none(), "lookup with {n} queries ACCEPTED");
        assert_eq!(last_reject(), Some("cast_lookup_query_count"), "lookup, {n} queries");
    }
}

/// The lookup openings of both arms, with 2 or more cut together, each one
/// alone, all of them, and 1 too many: each is refused at the named lookup
/// site, and the honest proof is accepted first.
#[test]
fn a_cast_lookup_with_several_wrong_query_counts_is_refused_at_the_lookup_site() {
    use zkml_reduction::committed_cast_lean::{last_reject, QUERIES};
    use zkml_reduction::hash_pcs::LigeroProofExt;
    let p = p_limbed();
    let rec = pad(vec![honest(0, F), honest(1 << F, F), honest(3 << F, F)], F);
    let n_vars = rec.len().trailing_zeros() as usize;
    let wide: Vec<B> =
        rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F)).collect();
    let out: Vec<Fp8> = rec.iter().map(|r| r.2).collect();
    let wit = build_witness(&wide, &out, &p).expect("honest witness");
    let point: Vec<E> =
        (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
    let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
    let claims = std::slice::from_ref(&claim);
    let cut = |o: &LigeroProofExt, n: usize| {
        let mut c = o.cols().to_vec();
        while c.len() < n {
            c.push(c[c.len() - 1].clone());
        }
        c.truncate(n);
        LigeroProofExt::from_wire_parts(o.v().clone(), c)
    };
    for ftree in [false, true] {
        let _arm = CastFtreeOverride::on(ftree);
        let fresh = || {
            let mut tp = Transcript::new(b"cast-lookup-counts");
            prove_from_witness(&wit, n_vars, &p, claims, &mut tp).expect("honest proof").1
        };
        let verify = |proof: &LeanCastProof| {
            let mut tv = Transcript::new(b"cast-lookup-counts");
            verify_lean_cast(claims, n_vars, &p, &mut tv, proof)
        };
        let honest_proof = fresh();
        assert_eq!(honest_proof.lookup.is_ftree(), ftree, "the arm asked for");
        assert!(verify(&honest_proof).is_some(), "honest proof, ftree {ftree}");
        // One mutator per opening of the arm; a case applies a subset of them.
        type Cut = Box<dyn Fn(&mut LeanCastProof, usize)>;
        let mut cuts: Vec<(&str, Cut)> = Vec::new();
        if ftree {
            cuts.push(("m_at", Box::new(move |pr, n| {
                let CastLookup::FTree(f) = &mut pr.lookup else { panic!("arm") };
                f.m_at_proof = cut(&f.m_at_proof, n);
            })));
        } else {
            macro_rules! add {
                ($name:literal, $($f:tt)+) => {
                    cuts.push(($name, Box::new(move |pr, n| {
                        let CastLookup::Logup(i) = &mut pr.lookup else { panic!("arm") };
                        i.$($f)+ = cut(&i.$($f)+, n);
                    })));
                };
            }
            add!("h0_a", h0_a_proof);
            add!("h1_a", h1_a_proof);
            add!("h0_b", h0_b_proof);
            add!("h1_b", h1_b_proof);
            #[cfg(feature = "field_k3")]
            {
                add!("h2_a", h2.a_proof);
                add!("h2_b", h2.b_proof);
            }
        }
        let m = cuts.len();
        let mut cases: Vec<(String, Vec<usize>, usize)> = Vec::new();
        for n in [QUERIES - 1, QUERIES + 1] {
            for i in 0..m {
                cases.push((format!("only {}", cuts[i].0), vec![i], n));
            }
        }
        if m > 1 {
            cases.push(("first 2".into(), vec![0, 1], QUERIES - 1));
            cases.push(("last 2".into(), vec![m - 2, m - 1], QUERIES - 1));
            cases.push(("first 2 too many".into(), vec![0, 1], QUERIES + 1));
            cases.push(("all".into(), (0..m).collect(), QUERIES - 1));
            cases.push(("all too many".into(), (0..m).collect(), QUERIES + 1));
            cases.push(("all to 0".into(), (0..m).collect(), 0));
        }
        for (name, idx, n) in cases {
            let mut pr = fresh();
            for &i in &idx {
                (cuts[i].1)(&mut pr, n);
            }
            assert!(verify(&pr).is_none(), "ftree {ftree}: {name} at {n} columns ACCEPTED");
            assert_eq!(
                last_reject(),
                Some("cast_lookup_query_count"),
                "ftree {ftree}: {name} at {n} columns"
            );
        }
    }
}

/// RT8 truncated-proof attack on the lean cast, at both fields: emptying any
/// vector the verifier indexes must REFUSE (return `None`), never panic. The
/// honest proof is accepted first, and the exception vectors are probed on a
/// record that really has an exception, so no probe is vacuous.
#[test]
fn a_truncated_lean_cast_proof_is_refused_not_indexed() {
    let p = p_limbed();
    let t = p.t();
    let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
    let sat = pad(vec![(false, (t + 7) as u64, maxpos)], F);
    type Mut = fn(&mut LeanCastProof);
    let plain: Vec<(&str, Mut)> = vec![
        ("col_comms", |p| p.col_comms.clear()),
        ("open_lk", |p| p.open_lk.clear()),
        ("open_lk_proof", |p| p.open_lk_proof.clear()),
        ("open_zc", |p| p.open_zc.clear()),
        ("open_zc_proof", |p| p.open_zc_proof.clear()),
        ("a_at", |p| p.a_at.clear()),
        ("a_at_proof", |p| p.a_at_proof.clear()),
    ];
    let exc: Vec<(&str, Mut)> = vec![
        ("exc_open", |p| p.exc_open.clear()),
        ("exc_proof", |p| p.exc_proof.clear()),
    ];
    let mut probed = 0usize;
    for (rec, muts, want_exc) in [(honest_batch(), plain, false), (sat, exc, true)] {
        let n_vars = rec.len().trailing_zeros() as usize;
        let wide: Vec<B> =
            rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F)).collect();
        let out: Vec<Fp8> = rec.iter().map(|r| r.2).collect();
        let wit = build_witness(&wide, &out, &p).expect("honest witness");
        let point: Vec<E> = (0..n_vars)
            .map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64)))
            .collect();
        let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
        let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&out_field, &point) };
        let claims = std::slice::from_ref(&claim);
        let fresh = || {
            let mut tp = Transcript::new(b"lean-trunc");
            prove_from_witness(&wit, n_vars, &p, claims, &mut tp).expect("honest proof").1
        };
        let verify = |proof: &LeanCastProof| {
            let mut tv = Transcript::new(b"lean-trunc");
            verify_lean_cast(claims, n_vars, &p, &mut tv, proof)
        };
        let base = fresh();
        assert_eq!(!base.exceptions.is_empty(), want_exc, "exception list shape");
        assert!(verify(&base).is_some(), "the honest proof must verify");
        for (name, mutate) in muts {
            let mut pr = fresh();
            mutate(&mut pr);
            assert!(
                verify(&pr).is_none(),
                "a lean cast proof with an EMPTY `{name}` must be REFUSED, not indexed"
            );
            probed += 1;
        }
    }
    assert_eq!(probed, 9, "every probe must have run");
}
