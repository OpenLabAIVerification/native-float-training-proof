//! RED-TEAM PROBE (sweep: the edges). Executed evidence for
//! `REDTEAM_SWEEP_EDGES.md`.
//!
//! Originally these tests DOCUMENTED DEFECTS. Since the fix pass (2026-08-03)
//! they assert the FIXED behaviour instead; the value each defect used to
//! produce is recorded in the doc comment, because that value IS the finding.
//! Every one of them fails if its fix is reverted (mutation-checked).

use std::panic::catch_unwind;
use zkml_proto::bf16::Bf16;
use zkml_proto::dyadic::Dyadic;
use zkml_proto::fixed::Fixed12;
use zkml_proto::fp8::Fp8;
use zkml_proto::runtime::{decide_budget, parse_cfs_quota, parse_cpu_list, parse_cpu_max, CpuBudget};

/// FINDING F3 (FIXED). `Fp8::quantize(NaN)` used to return
/// `Fp8{sign:false, exp:7, mantissa:0}` == exactly **1.0**, the multiplicative
/// identity, silently: every comparison against a NaN is false, so both the
/// saturation and the subnormal branch were skipped, and Rust's saturating
/// float->int cast sent NaN to 0 twice. A diverged training step therefore
/// proved a well-formed forward over fabricated data, and it VERIFIED.
#[test]
fn fp8_quantize_refuses_nan_instead_of_returning_one() {
    for x in [f64::NAN, -f64::NAN, 0.0f64 / 0.0f64, f64::INFINITY - f64::INFINITY] {
        let r = catch_unwind(|| Fp8::quantize(x));
        assert!(r.is_err(), "Fp8::quantize({x}) did not abort - it returned a value");
    }
    // Contrast, unchanged: infinity IS handled, clamped to max-normal. This is
    // the adjacent case that WAS covered, which is why the NaN hole survived.
    assert_eq!(Fp8::quantize(f64::INFINITY).dequantize(), 480.0);
    assert_eq!(Fp8::quantize(f64::NEG_INFINITY).dequantize(), -480.0);
}

/// FINDING F3 (FIXED), sibling: the identical hole in bf16 - `1.0` again. The
/// FTZ floor did not catch it either (`NaN < 2^FTZ_EXP` is false).
#[test]
fn bf16_quantize_refuses_nan_instead_of_returning_one() {
    assert!(catch_unwind(|| Bf16::quantize(f64::NAN)).is_err());
    assert!(catch_unwind(|| Bf16::quantize(-f64::NAN)).is_err());
    // Unchanged: the FTZ floor and the ordinary path still work.
    assert_eq!(Bf16::quantize(-1e-9), Bf16::ZERO);
    assert_eq!(Bf16::quantize(1.0).dequantize(), 1.0);
}

/// FINDING F3 (FIXED), the "fix one, grep for siblings" sweep. The same
/// float->dyadic shape exists in EVERY `Dyadic` format in the tree, with three
/// different silent-wrong outputs:
///
/// | format | pre-fix `quantize(NaN)` |
/// |---|---|
/// | `Fp8`     | **1.0** (exp 7, mantissa 0) |
/// | `Bf16`    | **1.0** (exp 127, mantissa 0) |
/// | `Fp16`    | **1.0** (exp 15, mantissa 0) |
/// | `Fp32`    | max-normal (fell into the `!is_finite()` branch with `Inf`) |
/// | `Fixed12` | `CAP_BITS` magnitude, POSITIVE sign (`f64::min` drops the NaN) |
#[test]
fn every_dyadic_format_refuses_nan() {
    assert!(catch_unwind(|| Fp8::quantize(f64::NAN)).is_err(), "Fp8");
    assert!(catch_unwind(|| Bf16::quantize(f64::NAN)).is_err(), "Bf16");
    assert!(catch_unwind(|| zkml_proto::fp16::Fp16::quantize(f64::NAN)).is_err(), "Fp16");
    assert!(catch_unwind(|| zkml_proto::fp32::Fp32::quantize(f64::NAN)).is_err(), "Fp32");
    assert!(catch_unwind(|| <Fixed12 as Dyadic>::quantize(f64::NAN)).is_err(), "Fixed12");
}

/// FINDING F14 (adjudicated, NOT changed). This "fp8" is deliberately an
/// E4M3-*like* format with **no NaN code reserved**, so its top exponent is a
/// live magnitude code and max-normal is `15*2^5 = 480`. OCP/IEEE `e4m3fn` -
/// which is what `torch._scaled_mm` runs in the FP8-native BASELINE the
/// headline divides by - reserves `S.1111.111` for NaN and saturates at 448.
///
/// The format constant is NOT changed: it is the format that is committed to,
/// proven, and byte-exactly mirrored by `python/export_llama.py`; moving it
/// would move every proof. It is a comparability caveat, and it is inert at the
/// measured operating point (`saturated = 0` on every layer of every M0-v6 rep).
#[test]
fn fp8_max_normal_is_480_not_the_448_of_e4m3fn() {
    let max = Fp8 { sign: false, exp: 15, mantissa: 7 };
    assert_eq!(max.dequantize(), 480.0);
    // 480 and 464 are representable here and are ABOVE e4m3fn's max finite
    // value of 448, which is this format's SECOND-largest code.
    assert_eq!(Fp8::quantize(475.0).dequantize(), 480.0);
    assert_eq!(Fp8 { sign: false, exp: 15, mantissa: 6 }.dequantize(), 448.0);
    // Rounding itself is correct (460 really is nearer 448 than 480):
    assert_eq!(Fp8::quantize(460.0).dequantize(), 448.0);
    // The code e4m3fn does not have. `S.1111.111` is NaN in e4m3fn; here it is
    // an ordinary finite magnitude, and it is the LAST code, so the top of our
    // range is one 32-wide step above e4m3fn's.
    assert_eq!(Fp8 { sign: true, exp: 15, mantissa: 7 }.dequantize(), -480.0);
    assert_eq!(<Fp8 as Dyadic>::to_bits(Fp8 { sign: false, exp: 15, mantissa: 7 }), 127);
    // Everything in [464, inf) lands on the code e4m3fn reads as NaN.
    assert_eq!(Fp8::quantize(464.0).dequantize(), 480.0); // exact midpoint, rounds up
    assert_eq!(Fp8::quantize(463.0).dequantize(), 448.0);
}

/// Control: the fp8 extremes that ARE handled correctly (max-normal, the
/// subnormal/normal boundary, signed zero). Could-not-break.
#[test]
fn fp8_extremes_that_are_correct() {
    let max = Fp8 { sign: false, exp: 15, mantissa: 7 };
    assert_eq!(max.dequantize(), 480.0);
    assert_eq!(Fp8::quantize(1e300).dequantize(), 480.0); // saturates, no wrap
    assert_eq!(Fp8::quantize(-1e300).dequantize(), -480.0);
    assert_eq!(Fp8::quantize(0.0).dequantize(), 0.0);
    assert_eq!(Fp8::quantize(-0.0).dequantize(), 0.0);
    // smallest subnormal = 1 * 2^-9
    let sub = Fp8 { sign: false, exp: 0, mantissa: 1 };
    assert_eq!(sub.dequantize(), 2f64.powi(-9));
    // round-trip every one of the 256 codes: dequantize -> quantize is identity
    for bits in 0u16..256 {
        let f = Fp8 {
            sign: (bits >> 7) & 1 == 1,
            exp: ((bits >> 3) & 0xF) as u8,
            mantissa: (bits & 0x7) as u8,
        };
        let rt = Fp8::quantize(f.dequantize());
        assert_eq!(rt.dequantize(), f.dequantize(), "code {bits} did not round-trip");
    }
}

/// FINDING F5, part 1: `parse_cpu_max` ROUNDS UP, exactly as `threads_for`
/// documents. This is the unit the in-tree test always covered.
#[test]
fn parse_cpu_max_rounds_up_as_documented() {
    assert_eq!(parse_cpu_max("2720000 100000"), Some(28)); // 27.2 -> 28
    assert_eq!(parse_cpu_max("2040000 100000"), Some(21)); // 20.4 -> 21
    assert_eq!(parse_cfs_quota("1530000", "100000"), Some(16)); // 15.3 -> 16
}

/// FINDING F5, part 2 (FIXED): ...and the round-up now SURVIVES the caller.
///
/// It did not before. `effective_cpu_quota` clamped with
/// `n.min(available_parallelism())`, and on Linux that API applies the same
/// cgroup quota and FLOORS it, so `min(28, 27) == 27`. Every box run on record
/// logged the floor - 34x `rayon pool = 27 (cgroup quota)` at a 27.20-vCPU
/// quota, 12x `= 20` at 20.40 - while the unit test asserting `Some(28)` stayed
/// green. The clamp now bounds against the machine's ONLINE CPU COUNT, which is
/// quota-blind.
#[test]
fn the_cpu_quota_round_up_survives_the_clamp() {
    assert_eq!(decide_budget(None, parse_cpu_max("2720000 100000"), 128), CpuBudget::CgroupQuota(28));
    assert_eq!(decide_budget(None, parse_cpu_max("2040000 100000"), 128), CpuBudget::CgroupQuota(21));
    // The clamp still does its job against a quota bigger than the machine.
    assert_eq!(decide_budget(None, Some(1000), 128), CpuBudget::CgroupQuota(128));
    // ...and the online-CPU-list parser that supplies the bound.
    assert_eq!(parse_cpu_list("0-127"), Some(128));
    assert_eq!(parse_cpu_list("0-27,32-35"), Some(32));
    assert_eq!(parse_cpu_list("nonsense"), None);
}

/// FINDING F5, part 3: malformed / hostile cpu.max inputs. All of these degrade
/// to `None` ("no quota info"), never to zero threads. Could-not-break.
#[test]
fn parse_cpu_max_is_robust_to_malformed_input() {
    for s in [
        "",
        "max",            // one field only
        "max 100000",     // unlimited
        "max 100000\n",
        "2720000",        // missing period
        "2720000 0",      // zero period
        "0 100000",       // zero quota
        "-1 100000",      // v1 sentinel in a v2 file (unparseable as u128)
        "abc def",
        "\0\0\0",
        "2720000 100000 trailing garbage", // extra fields ignored
        "  2720000   100000  ",            // whitespace
    ] {
        let got = parse_cpu_max(s);
        assert!(
            got.is_none() || got == Some(28),
            "cpu.max {s:?} produced {got:?}"
        );
        assert_ne!(got, Some(0), "cpu.max {s:?} produced ZERO threads");
        // ...and whatever it produced, the budget is never zero threads.
        assert!(decide_budget(None, got, 128).threads() >= 1);
    }
    // Absurdly large quota must not overflow/panic; it is clamped by the host
    // bound in decide_budget.
    let huge = parse_cpu_max("340282366920938463463374607431768211455 1");
    assert!(huge.is_some());
    assert_eq!(decide_budget(None, huge, 128), CpuBudget::CgroupQuota(128));
    // v1 unlimited sentinel and non-positive periods.
    assert_eq!(parse_cfs_quota("-1", "100000"), None);
    assert_eq!(parse_cfs_quota("1530000", "0"), None);
    assert_eq!(parse_cfs_quota("1530000", "-100"), None);
}
