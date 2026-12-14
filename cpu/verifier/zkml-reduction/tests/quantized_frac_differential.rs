//! **DIFFERENTIAL GATE FOR `fp8fix-0924` — `quantized_frac` must be
//! BIT-IDENTICAL to the spelling it replaced, on every input.**
//!
//! `scale::quantized_frac` gained two things
//! (`full_zkp_training@8ce4b36f:cpu/docs/findings/fp8-frac-the-next-lever-2026-09-23.md` §5.2):
//!
//! * **B**, an early exit the moment the scan attains the format's ceiling, and
//! * **C**, a chunked parallel arm in place of `par_iter`'s split-to-the-leaf.
//!
//! B is DATA-DEPENDENT — it changes which elements are read — so "a `max` is
//! order-free" is an argument about C alone and covers nothing about B. And the
//! result is a DECLARED EXPONENT that reaches the transcript.
//!
//! The six `fs_transcript_fingerprint_golden*` tests are the standing transcript
//! gate and they stay green, but their fixtures run at `d_model 4 / d_ff 8 /
//! d_head 4`: every buffer they build is orders of magnitude under
//! `stark::requant_ext::PAR_MIN = 4096`, so they cannot reach the parallel arm
//! at all and they reach the early exit only through its shortest path. A green
//! pin table is evidence about the code path it REACHES
//! (`cuda-gated-test-is-not-a-test`).
//!
//! So this file runs the OLD spelling — transcribed verbatim from `1fc9257` —
//! against the shipped one over a sweep that crosses `PAR_MIN` and the 16 384
//! chunk width in both directions, plants the ceiling-attaining element at
//! index 0, at every split boundary and at the very last element, and includes
//! fixtures where the early exit fires immediately and where it can NEVER fire.
//!
//! It also runs the formats the early exit must NOT fire for. That is not
//! belt-and-braces: `scale::format_max` — the obvious ceiling to reach for —
//! returns `Frac(0)` for `Fp32`/`Fp16`/`Fixed12`, which as an early-exit bound
//! would end every scan at element 0 with the answer 0; and for `Bf16` it
//! returns the DECLARED grid floor 21 while `Bf16::dyadic`'s subnormal arm
//! reaches 133. Either would be a silently wrong declared exponent, and both
//! have a case below.
//!
//! A red result here means a merged track moved a declared exponent. Do not
//! re-pin; report it.

use zkml_reduction::bf16::Bf16;
use zkml_reduction::dyadic::Dyadic;
use zkml_reduction::fixed::Fixed12;
use zkml_reduction::fp8::Fp8;
use zkml_reduction::fp32::Fp32;
use zkml_reduction::scale::{format_max, quantized_frac};
use zkml_reduction::stark::requant_ext::PAR_MIN;

/// `scale::quantized_frac`'s body exactly as it stood at `1fc9257`, transcribed
/// line for line — including the `par_iter` arm and its `PAR_MIN` gate.
fn old_quantized_frac<T: Dyadic>(v: &[T]) -> u32 {
    use rayon::prelude::*;
    let one = |q: &T| -> u32 {
        let (_, m, k) = q.dyadic();
        if m != 0 && k < 0 {
            (-k) as u32
        } else {
            0
        }
    };
    if v.len() >= PAR_MIN {
        v.par_iter().map(one).max().unwrap_or(0)
    } else {
        v.iter().map(one).max().unwrap_or(0)
    }
}

/// `quantized_frac`'s parallel chunk width — `PAR_MIN`, the same constant its
/// serial prefix is cut at. Restated under its own name so the sweep's boundary
/// cases say WHICH boundary they are straddling, and so they keep meaning that
/// if the two ever diverge.
const FRAC_CHUNK: usize = PAR_MIN;

#[track_caller]
fn differ<T: Dyadic + std::fmt::Debug>(v: &[T], what: &str) {
    assert_eq!(
        quantized_frac(v).get(),
        old_quantized_frac(v),
        "DECLARED EXPONENT MOVED: {what} (len {})",
        v.len()
    );
}

/// Every length the two arms and the chunk split can tell apart.
fn lengths() -> Vec<usize> {
    vec![
        0,
        1,
        2,
        7,
        63,
        127,
        128,
        129,
        255,
        256,
        327, // the measured mean index of first attainment
        1023,
        1024,
        PAR_MIN - 1,
        PAR_MIN,
        PAR_MIN + 1,
        PAR_MIN + 13,
        4636, // the measured MAX index of first attainment, past PAR_MIN
        2 * PAR_MIN,
        FRAC_CHUNK - 1,
        FRAC_CHUNK,
        FRAC_CHUNK + 1,
        FRAC_CHUNK + PAR_MIN,
        2 * FRAC_CHUNK + 7,
        3 * FRAC_CHUNK + 4097,
        131_072, // the real 1B attention weight tensor width
        131_072 + 1237, // and a RAGGED buffer well past every split boundary
    ]
}

/// The whole fp8 alphabet, in code order.
fn alphabet() -> Vec<Fp8> {
    (0..256u32)
        .map(|b| Fp8 { sign: b & 0x80 != 0, exp: ((b >> 3) & 0xF) as u8, mantissa: (b & 0x7) as u8 })
        .collect()
}

/// An fp8 code whose frac is 0 — `exp >= 10`, so the early exit can never fire
/// on it. `exp = 11 + (i % 5)` keeps the filler varied rather than constant.
fn coarse(i: usize) -> Fp8 {
    Fp8 { sign: i % 3 == 0, exp: 11 + (i % 5) as u8, mantissa: (i % 8) as u8 }
}

/// **THE SWEEP.** Old against new over every length, on fixtures chosen so that
/// the early exit fires at index 0, fires at a split boundary, fires at the very
/// last element, and never fires at all.
#[test]
fn quantized_frac_is_bit_identical_to_the_pre_early_exit_spelling() {
    let alpha = alphabet();
    let tiny = Fp8 { sign: false, exp: 0, mantissa: 1 }; // 2^-9, frac 9 = the ceiling
    let neg_zero = Fp8 { sign: true, exp: 0, mantissa: 0 };
    let fp8_480 = Fp8 { sign: false, exp: 15, mantissa: 7 }; // THIS tree's max; torch NaNs here
    let fp8_448 = Fp8 { sign: false, exp: 15, mantissa: 6 };

    for n in lengths() {
        // (1) THE WHOLE ALPHABET, TILED. Saturates, and the first subnormal is
        //     at code 1, so the exit fires almost immediately at every length.
        differ(&(0..n).map(|i| alpha[i % 256]).collect::<Vec<_>>(), "alphabet tiled");

        // (2) THE ALPHABET IN REVERSE — the coarse codes come first, so the
        //     exit fires late instead of early at the same lengths.
        differ(&(0..n).map(|i| alpha[255 - i % 256]).collect::<Vec<_>>(), "alphabet reversed");

        // (3) COARSE ONLY: frac 0 everywhere. The early exit CANNOT fire, and
        //     the whole buffer is scanned on both spellings. A reduction that
        //     saturated on every fixture would pin nothing about the exit.
        let coarse_buf: Vec<Fp8> = (0..n).map(coarse).collect();
        differ(&coarse_buf, "coarse — the exit never fires");
        assert_eq!(quantized_frac(&coarse_buf).get(), 0, "the coarse fixture must not saturate");

        // (4) ONE CEILING ELEMENT PLANTED, coarse elsewhere — at index 0, at
        //     every boundary the two splits have, and at the last element.
        for at in [
            0,
            1,
            // `scan_frac`'s 64-element block boundary: the ceiling is tested
            // once per block, so just inside, exactly on and just past a block
            // edge are three different paths through the exit.
            63,
            64,
            65,
            127,
            128,
            327,
            PAR_MIN - 1,
            PAR_MIN,
            PAR_MIN + 1,
            FRAC_CHUNK - 1,
            FRAC_CHUNK,
            FRAC_CHUNK + 1,
            2 * FRAC_CHUNK,
            n.saturating_sub(1),
        ] {
            if at >= n {
                continue;
            }
            let mut v = coarse_buf.clone();
            v[at] = tiny;
            differ(&v, &format!("one ceiling element at {at}"));
            assert_eq!(quantized_frac(&v).get(), 9, "a planted 2^-9 is the answer at {at}");
        }

        // (5) ONE SUB-CEILING ELEMENT, coarse elsewhere: frac 5, which the exit
        //     must see and NOT stop on. Placed past the serial prefix so the
        //     parallel arm is the one that has to carry it.
        if n > PAR_MIN {
            let mut v = coarse_buf.clone();
            let at = n - 1;
            v[at] = Fp8 { sign: false, exp: 5, mantissa: 3 }; // k = 5-10 = -5
            differ(&v, "one frac-5 element in the parallel tail");
            assert_eq!(quantized_frac(&v).get(), 5, "a sub-ceiling max must not be truncated");
        }

        // (5b) **AN EARLIER, SMALLER MAX MUST NOT BE MISTAKEN FOR THE ANSWER** —
        //      at EVERY frac between 1 and the ceiling. One frac-`f` element in
        //      the first block and the ceiling in the last: this separates an
        //      exit that stops on "found something" (answers `f`), an exit whose
        //      ceiling is `f` (answers `f`), and the correct one (answers 9).
        //      Without the whole range of `f` a ceiling that is merely one too
        //      low survives — measured: the sweep passed a `ceil - 1` mutant
        //      until this loop existed, because no other fixture ever leaves a
        //      BLOCK whose max is exactly 8.
        for f in 1..=9u8 {
            if n <= 64 {
                break;
            }
            let mut v = coarse_buf.clone();
            v[3] = Fp8 { sign: false, exp: 10 - f, mantissa: 3 }; // frac f, first block
            v[n - 1] = tiny; // frac 9, last block
            differ(&v, &format!("frac {f} early, the ceiling last"));
            assert_eq!(quantized_frac(&v).get(), 9, "an earlier frac {f} is not the answer");
        }

        // (6) ZEROS, BOTH SIGNS — `m == 0`, so frac 0 and never an exit.
        differ(
            &(0..n).map(|i| if i % 2 == 0 { Fp8::ZERO } else { neg_zero }).collect::<Vec<_>>(),
            "+0 / -0",
        );

        // (7) THE GRID EDGES: 480 (a VALUE here, not torch's NaN slot) and 448.
        differ(
            &(0..n).map(|i| if i % 2 == 0 { fp8_480 } else { fp8_448 }).collect::<Vec<_>>(),
            "448 / 480 grid edges",
        );

        // (8) SUBNORMALS ONLY — the ceiling at every single index.
        differ(
            &(0..n)
                .map(|i| Fp8 { sign: i % 2 == 0, exp: 0, mantissa: 1 + (i % 7) as u8 })
                .collect::<Vec<_>>(),
            "subnormals only",
        );

        // (9) PSEUDO-RANDOM FULL RANGE, deterministic: a cheap LCG so a red
        //     result is reproducible from the length alone.
        let mut s = 0x243F_6A88_85A3_08D3u64 ^ (n as u64);
        differ(
            &(0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let b = (s >> 33) as u32 & 0xFF;
                    Fp8 {
                        sign: b & 0x80 != 0,
                        exp: ((b >> 3) & 0xF) as u8,
                        mantissa: (b & 0x7) as u8,
                    }
                })
                .collect::<Vec<_>>(),
            "pseudo-random full range",
        );
    }
}

/// Every single fp8 encoding, ALONE and as the only fine element in a buffer
/// long enough to take the parallel arm.
#[test]
fn every_fp8_encoding_agrees_alone_and_past_par_min() {
    let filler: Vec<Fp8> = (0..3 * FRAC_CHUNK + 13).map(coarse).collect();
    for q in alphabet() {
        differ(&[q], "single encoding");
        let mut v = filler.clone();
        let at = v.len() - 1; // past both the serial prefix and the first chunks
        v[at] = q;
        differ(&v, "single encoding at the end of a parallel buffer");
    }
}

/// **THE MEASUREMENT**, at the real 1B attention weight tensor width. Not a
/// gate — it asserts nothing about wall — so it is `#[ignore]`d and run by hand:
///
/// ```text
/// cargo test --release -p zkml-reduction --test quantized_frac_differential \
///     -- --ignored --nocapture
/// ```
///
/// Three populations, because the lever is data-dependent and quoting one number
/// would hide that: SATURATING (what the real checkpoint is — every one of its
/// 1280 attention weight tensors reduces to 9, first attained at element 327 of
/// 131 072), LATE (the measured worst case, 4636), and COARSE (never attains the
/// ceiling, so lever B cannot fire and only lever C is left).
///
/// It also runs the ACTIVATION widths (rows 5-11 of the finding's call table,
/// 64-2048 elements) — those are under `PAR_MIN` and were never parallel, so
/// what has to be shown there is that the branchy scan did NOT regress a path
/// the old iterator chain could auto-vectorise.
#[test]
#[ignore]
fn measure_quantized_frac_at_the_real_weight_width() {
    use std::time::Instant;
    const N: usize = 131_072;
    const BATCH: usize = 500;
    const BATCHES: usize = 12;
    // MIN over batches, not the mean: this laptop shares its cores with a build,
    // so the mean measures the neighbours and the min measures the code.
    let best = |f: &dyn Fn(&[Fp8]) -> u32, v: &[Fp8]| -> f64 {
        (0..BATCHES)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..BATCH {
                    std::hint::black_box(f(std::hint::black_box(v)));
                }
                t.elapsed().as_secs_f64() * 1e6 / BATCH as f64
            })
            .fold(f64::INFINITY, f64::min)
    };
    let mut base: Vec<Fp8> = (0..N).map(coarse).collect();
    let tiny = Fp8 { sign: false, exp: 0, mantissa: 1 };
    println!("rayon pool = {} threads, n = {N}, chunk = {FRAC_CHUNK}", rayon::current_num_threads());
    println!("{:<34} {:>12} {:>12} {:>10}", "population", "old µs/call", "new µs/call", "ratio");
    for (name, at) in [("saturating @327", Some(327)), ("late @4636", Some(4636)), ("coarse (never)", None)] {
        base.iter_mut().for_each(|q| *q = coarse(0));
        if let Some(at) = at {
            base[at] = tiny;
        }
        let want = old_quantized_frac(&base);
        let old_us = best(&old_quantized_frac::<Fp8>, &base);
        let new_us = best(&|v: &[Fp8]| quantized_frac(v).get(), &base);
        assert_eq!(quantized_frac(&base).get(), want, "{name}");
        println!("{name:<34} {old_us:>12.2} {new_us:>12.2} {:>9.1}x", old_us / new_us);
    }
    // The SERIAL side, at the widths the activation call sites actually use.
    for n in [64usize, 2048] {
        for (pop, at) in [("saturating", Some(n / 4)), ("coarse", None)] {
            let mut v: Vec<Fp8> = (0..n).map(coarse).collect();
            if let Some(at) = at {
                v[at] = tiny;
            }
            let old_us = best(&old_quantized_frac::<Fp8>, &v);
            let new_us = best(&|v: &[Fp8]| quantized_frac(v).get(), &v);
            println!(
                "{:<34} {old_us:>12.3} {new_us:>12.3} {:>9.1}x",
                format!("n={n} {pop} (serial)"),
                old_us / new_us
            );
        }
    }
    println!("ratio = old / new, i.e. how much LESS wall the new spelling costs.");
}

/// **THE EARLY EXIT MUST NOT FIRE FOR A FORMAT WHOSE CEILING IS NOT PROVED.**
///
/// `format_max` is not a bound over bit patterns for `Bf16` (declared 21;
/// `Bf16::dyadic`'s subnormal arm is `k = -BIAS - 6 = -133`) and is a permissive
/// `Frac(0)` for `Fp32` and `Fixed12`. Had either been used as the exit bound,
/// each case here would come back wrong — 21 instead of 133, or 0 instead of the
/// true frac. The old spelling had no exit at all, so it is the oracle.
#[test]
fn formats_without_a_proved_ceiling_scan_to_the_end() {
    // A bf16 SUBNORMAL bit pattern: `quantize` can never produce one (it flushes
    // below 2^FTZ_EXP), but `quantized_frac` does not get to assume its input
    // came from `quantize`.
    let bf_sub = Bf16 { sign: false, exp: 0, mantissa: 1 };
    assert_eq!(bf_sub.dyadic().2, -133, "the bf16 subnormal arm is k = -BIAS - 6");
    assert!(
        old_quantized_frac(&[bf_sub]) > format_max::<Bf16>().get(),
        "and it is PAST the declared grid floor — which is why format_max is not the bound"
    );

    // Long enough to take the parallel arm, with the deep element last so a
    // prefix-only or first-chunk-only scan would miss it.
    let n = 2 * FRAC_CHUNK + 7;
    let mut bf: Vec<Bf16> = (0..n).map(|i| Bf16::quantize(1.0 + i as f64)).collect();
    differ(&bf, "bf16, integral (frac 0)");
    bf[n - 1] = bf_sub;
    differ(&bf, "bf16 with a subnormal bit pattern in the last chunk");
    assert_eq!(quantized_frac(&bf).get(), 133, "the scan must run past the declared 21");

    // A bf16 buffer that DOES stop at the declared floor, so the case above is
    // not the only bf16 shape in the gate.
    let mut fine: Vec<Bf16> = (0..n).map(|i| Bf16::quantize(2f64.powi(-14) * (1 + i % 3) as f64)).collect();
    differ(&fine, "bf16 at the FTZ floor");
    assert_eq!(quantized_frac(&fine).get(), format_max::<Bf16>().get(), "the FTZ floor IS 21");

    // **THE KILLER SHAPE FOR A `format_max` EXIT**: the declared floor attained
    // at index 0, the real max in the last chunk. An exit at 21 stops on the
    // first element and answers 21 for a buffer whose frac is 133.
    fine[n - 1] = bf_sub;
    differ(&fine, "bf16 at 21 from index 0, with a frac-133 element last");
    assert_eq!(quantized_frac(&fine).get(), 133, "a declared-floor exit would answer 21 here");

    // `format_max` is Frac(0) for these two, so the shape that separates is a
    // buffer whose SERIAL PREFIX is all frac 0: an exit at 0 returns 0 from the
    // prefix and never looks at the tail that carries the answer.
    assert_eq!(format_max::<Fp32>().get(), 0, "Fp32 has no declared bound");
    assert_eq!(format_max::<Fixed12>().get(), 0, "Fixed12 has no declared bound");
    // `Fp32::dyadic` does not reduce the mantissa (nor does `Fp8`'s), so the
    // frac of a normal is `max(0, 150 - exp)` and only values at or above 2^23
    // carry frac 0.
    let mut f32s: Vec<Fp32> =
        (0..n).map(|i| Fp32::quantize(2f64.powi(23 + (i % 8) as i32))).collect();
    differ(&f32s, "fp32, frac-0 prefix");
    assert_eq!(quantized_frac(&f32s).get(), 0, "2^23 and up are integers at the fp32 grid");
    f32s[n - 1] = Fp32::quantize(1.0);
    differ(&f32s, "fp32, frac-0 prefix with a frac-23 element last");
    assert_eq!(quantized_frac(&f32s).get(), 23, "a Frac(0) exit would answer 0 here");

    // `Fixed12` is frac `LN_FRAC = 8` for every nonzero magnitude and 0 for
    // zero, so zeros are its frac-0 prefix.
    let mut fx: Vec<Fixed12> = vec![Fixed12::quantize(0.0); n];
    differ(&fx, "fixed12, all zero");
    assert_eq!(quantized_frac(&fx).get(), 0, "zero carries no grid");
    fx[n - 1] = Fixed12::quantize(1.0 / 8.0);
    differ(&fx, "fixed12, zero prefix with a nonzero element last");
    assert_eq!(quantized_frac(&fx).get(), 8, "a Frac(0) exit would answer 0 here");
}
