//! **DIFFERENTIAL GATE FOR `cores-0923` + `hoist-0923` — the two weight-side
//! scale readings must be BIT-IDENTICAL to the spellings they replaced.**
//!
//! Both merges rewrote functions that sit on the weight-side scale path, and
//! both declared byte-neutrality *by argument* (associativity of `min`/`max`)
//! rather than by execution. The six `fs_transcript_fingerprint_golden*` tests
//! are the standing transcript gate, but their fixtures are small: every buffer
//! they build is far under `stark::requant_ext::PAR_MIN = 4096`, so the
//! `par_iter` arm that both rewrites introduce is UNREACHABLE from them. A gate
//! that cannot reach the changed branch is not a gate on it
//! (`cuda-gated-test-is-not-a-test`).
//!
//! This file runs the OLD spelling of each function — transcribed verbatim from
//! the pre-merge source — against the shipped one over a sweep that crosses
//! `PAR_MIN` in both directions, lands the extremal element at every split
//! boundary that matters, and covers zeros, subnormal-scale magnitudes, the fp8
//! grid edges (448 / 480 — this alphabet's `MAX_EXP = 15`, `MAX_MANT = 7`, so
//! 480 is a VALUE here and not the NaN slot `float8_e4m3fn` reserves) and the
//! per-128 block boundaries.
//!
//! A red result here means a merged track moved a DECLARED EXPONENT, which is
//! in the transcript. Do not re-pin; report it.

use zkml_reduction::fp8::Fp8;
use zkml_reduction::goldilocks::Goldilocks as B;
use zkml_reduction::scale::{self, LEAF_FRAC_MAX, LEAF_MAG_MAX};
use zkml_reduction::stark::requant_ext::PAR_MIN;
use zkml_reduction::wide;

/// The body of `scale::leaf_frac_and_mantissa_bits` as it stood at `eae58f9`
/// (the commit `cores-0923` merged onto), transcribed line for line. Returns
/// `(frac, mantissa_bits)` because `LeafReading`'s fields are private.
fn old_leaf_reading(vals: &[B]) -> Option<(u32, u32)> {
    let mut drop = LEAF_FRAC_MAX;
    let mut max_m = 0u64;
    for &v in vals {
        if v == B::from(0u64) {
            continue;
        }
        let (_, m) = wide::decompose_exact_dyadic::<B>(v, LEAF_FRAC_MAX, LEAF_MAG_MAX)?;
        if m != 0 {
            drop = drop.min(m.trailing_zeros());
        }
        max_m = max_m.max(m);
    }
    let widest = max_m >> drop;
    let mantissa_bits = if vals.is_empty() { 0 } else { 64 - widest.max(1).leading_zeros() };
    Some((LEAF_FRAC_MAX - drop, mantissa_bits))
}

/// The body of `resident::model::faithful_inference::fp8_finest_frac` as it
/// stood at `eae58f9`, transcribed line for line. `cores-0923` replaced it with
/// a delegation to `scale::quantized_frac`, which takes a `par_iter` arm this
/// one never had.
fn old_fp8_finest_frac(v: &[Fp8]) -> u32 {
    v.iter()
        .map(|q| {
            let (_, m, k) = q.dyadic();
            if m != 0 && k < 0 { (-k) as u32 } else { 0 }
        })
        .max()
        .unwrap_or(0)
}

/// Deterministic, seeded, no dependency: xorshift64*.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// `m · 2^-k`, subject to the range `decompose_exact_dyadic(·, 40, 52)` admits:
/// the integer `m · 2^(40-k)` must fit in `LEAF_MAG_MAX = 52` bits, i.e.
/// `bits(m) <= 12 + k`.
fn elem(sign: bool, m: u64, k: u32) -> B {
    wide::fixed_point_to_field::<B>(sign, m, k)
}

/// Every length that can change how rayon splits, plus the per-128 block
/// boundaries the committed columns are cut on.
const LENS: &[usize] = &[
    0, 1, 2, 3, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 4095, 4096, 4097, 8191,
    8192, 8193, 12288, 16385,
];

/// `(m, k)` pairs worth planting deliberately: zero, the one-bit floor, the fp8
/// grid edges as integers, the widest legal mantissa, and integer-valued
/// weights whose mantissa carries MORE than `LEAF_FRAC_MAX` trailing zeros —
/// the only input class a lost clamp can reach.
const PLANTS: &[(u64, u32)] = &[
    (0, 0),
    (1, 0),
    (1, 1),
    (1, 40),
    (3, 40),
    (7, 3),
    (8, 3),
    (15, 4),
    (448, 0),
    (448, 6),
    (480, 0),
    (480, 5),
    (4095, 0),
    (4096, 1),
    (1 << 11, 0),
    (1 << 30, 20),
    (1 << 51, 40),
    ((1u64 << 52) - 1, 40),
];

fn buffers() -> Vec<(String, Vec<B>)> {
    let mut out: Vec<(String, Vec<B>)> = Vec::new();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);

    for &n in LENS {
        // (a) all zeros — `drop` never moves off the identity.
        out.push((format!("zeros n={n}"), vec![B::from(0u64); n]));

        // (b) random over the whole legal (m, k) box.
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let k = (rng.next() % (LEAF_FRAC_MAX as u64 + 1)) as u32;
            let bits = (rng.next() % (12 + k as u64 + 1)) as u32;
            let m = if bits == 0 { 0 } else { rng.next() % (1u64 << bits) };
            v.push(elem(rng.next() & 1 == 1, m, k));
        }
        out.push((format!("random n={n}"), v));

        // (c) INTEGERS ONLY, every mantissa even — at frac 40 each carries >= 41
        // trailing zeros, strictly past `LEAF_FRAC_MAX`. This is the class the
        // per-element `.min(LEAF_FRAC_MAX)` exists for: a `reduce` may combine
        // two mapped items without ever meeting the identity, and an unclamped
        // `drop` then underflows `LEAF_FRAC_MAX - drop`.
        out.push((
            format!("even integers n={n}"),
            (0..n).map(|i| elem(i % 4 == 3, 2 * ((i as u64 % 512) + 1), 0)).collect(),
        ));

        // (d) one FINEST element planted at each split-relevant index, over a
        // coarse background, so a wrong split cannot keep the extremum with the
        // elements that hide it.
        if n > 0 {
            for &j in &[0usize, 1, n / 2, n.saturating_sub(1), n.min(128) - 1, n.min(4096) - 1] {
                let j = j.min(n - 1);
                let mut v: Vec<B> = (0..n).map(|i| elem(false, (i as u64 % 97) + 1, 4)).collect();
                v[j] = elem(true, 1, LEAF_FRAC_MAX); // the finest legal grid
                out.push((format!("finest at {j} of n={n}"), v));

                let mut w: Vec<B> = (0..n).map(|i| elem(false, (i as u64 % 89) + 1, 12)).collect();
                w[j] = elem(false, (1u64 << 52) - 1, LEAF_FRAC_MAX); // the WIDEST
                out.push((format!("widest at {j} of n={n}"), w));
            }
        }

        // (e) the planted set, cycled — every deliberate magnitude in one buffer,
        // including both fp8 grid edges and a zero.
        if n > 0 {
            out.push((
                format!("plants cycled n={n}"),
                (0..n)
                    .map(|i| {
                        let (m, k) = PLANTS[i % PLANTS.len()];
                        elem(i % 3 == 0, m, k)
                    })
                    .collect(),
            ));
        }
    }
    out
}

#[test]
fn the_parallel_leaf_reading_is_the_serial_loop_it_replaced() {
    let cases = buffers();
    assert!(cases.len() > 300, "the sweep must be broad, got {}", cases.len());
    let mut crossed = 0usize;
    for (what, vals) in &cases {
        let old = old_leaf_reading(vals);
        let new = scale::leaf_frac_and_mantissa_bits(vals);
        match (old, new) {
            (Some((of, ob)), Some(r)) => {
                assert_eq!(
                    (of, ob),
                    (r.frac().get(), r.mantissa_bits()),
                    "LEAF READING MOVED on `{what}` (n = {}): serial said \
                     (frac {of}, bits {ob}), the shipped parallel one says \
                     (frac {}, bits {}). This is a DECLARED EXPONENT and it is in \
                     the transcript.",
                    vals.len(),
                    r.frac().get(),
                    r.mantissa_bits(),
                );
            }
            (None, None) => {}
            (a, b) => panic!(
                "REFUSAL SET MOVED on `{what}` (n = {}): serial {:?}, shipped {:?}",
                vals.len(),
                a.is_some(),
                b.is_some()
            ),
        }
        if vals.len() >= PAR_MIN {
            crossed += 1;
        }
    }
    assert!(crossed > 40, "the sweep must reach the par_iter arm, crossed {crossed}");

    // FAIL-CLOSED IN THE SAME DIRECTION, on both sides of the split threshold —
    // the serial `?` short-circuits on the first refusing element and the
    // parallel `reduce` does not, so the refusal must be shown to survive a
    // refusing element at the FRONT and at the BACK of a parallel-sized buffer.
    let bad = elem(false, 3, 45); // true frac 45 > LEAF_FRAC_MAX
    for n in [1usize, 127, 4096, 8193] {
        for &j in &[0usize, n / 2, n - 1] {
            let mut v: Vec<B> = (0..n).map(|i| elem(false, (i as u64 % 31) + 1, 6)).collect();
            v[j] = bad;
            assert!(
                old_leaf_reading(&v).is_none(),
                "control: the serial loop refuses frac 45 (n={n}, j={j})"
            );
            assert!(
                scale::leaf_frac_and_mantissa_bits(&v).is_none(),
                "REFUSAL LOST: the shipped reading answered where the serial loop \
                 refused (n={n}, j={j}) — it would hand the wall-#7 guard a width \
                 for a tensor nothing bounds"
            );
        }
    }
}

#[test]
fn quantized_frac_is_the_serial_fp8_finest_frac_it_replaced() {
    // EXHAUSTIVE over the alphabet: 2 signs x 16 exponents x 8 mantissas = 256
    // codes, which is every `Fp8` there is.
    let all: Vec<Fp8> = (0..256u32)
        .map(|c| Fp8 {
            sign: c & 128 != 0,
            exp: ((c >> 3) & 15) as u8,
            mantissa: (c & 7) as u8,
        })
        .collect();
    assert_eq!(all.len(), 256);

    // The two fp8 grid edges this alphabet actually has. `MAX_EXP = 15`,
    // `MAX_MANT = 7` with no NaN reservation, so the top value is 480 and 448 is
    // its neighbour — NOT torch's `float8_e4m3fn`, which saturates at 448.
    let top = Fp8 { sign: false, exp: 15, mantissa: 7 };
    let next = Fp8 { sign: false, exp: 15, mantissa: 6 };
    assert_eq!(top.dequantize(), 480.0, "this alphabet's max is 480, not 448");
    assert_eq!(next.dequantize(), 448.0);

    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let mut cases: Vec<(String, Vec<Fp8>)> = Vec::new();
    for &n in LENS {
        cases.push((format!("zeros n={n}"), vec![Fp8::ZERO; n]));
        cases.push((format!("all codes cycled n={n}"), (0..n).map(|i| all[i % 256]).collect()));
        cases.push((
            format!("random n={n}"),
            (0..n).map(|_| all[(rng.next() % 256) as usize]).collect(),
        ));
        cases.push((format!("grid edges n={n}"), (0..n).map(|i| if i % 2 == 0 { top } else { next }).collect()));
        if n > 0 {
            // The FINEST code (the smallest subnormal, `exp = 0, mant = 1`,
            // k = -9) planted at each split-relevant index over an all-coarse
            // background of integers, which score 0.
            for &j in &[0usize, 1, n / 2, n - 1, n.min(128) - 1, n.min(4096) - 1] {
                let j = j.min(n - 1);
                let mut v = vec![top; n];
                v[j] = Fp8 { sign: true, exp: 0, mantissa: 1 };
                cases.push((format!("finest code at {j} of n={n}"), v));
            }
        }
    }
    assert!(cases.len() > 200, "the sweep must be broad, got {}", cases.len());

    let mut crossed = 0usize;
    for (what, v) in &cases {
        assert_eq!(
            old_fp8_finest_frac(v),
            scale::quantized_frac(v).get(),
            "QUANTIZED FRAC MOVED on `{what}` (n = {}): the serial \
             `fp8_finest_frac` and the shipped `quantized_frac` disagree. This is \
             a DECLARED EXPONENT and it is in the transcript.",
            v.len()
        );
        if v.len() >= PAR_MIN {
            crossed += 1;
        }
    }
    assert!(crossed > 30, "the sweep must reach the par_iter arm, crossed {crossed}");
}
