//! Host executor/differential checks for the production typed-SSA frontend.
//!
//! These tests compare circuit satisfaction with independent native Rust f32
//! operations. They generate no cryptographic proofs and establish neither a
//! formal refinement of a CPU binary nor GPU/stock-PyTorch equivalence.
use std::hint::black_box;
use zkml_reduction::adamw_ssa::{Op, operation_circuit};

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    op: Op,
    a: u32,
    b: Option<u32>,
    c: Option<u32>,
}

impl Case {
    fn binary(name: &'static str, op: Op, a: u32, b: u32) -> Self {
        Self {
            name,
            op,
            a,
            b: Some(b),
            c: None,
        }
    }
    fn sqrt(name: &'static str, a: u32) -> Self {
        Self {
            name,
            op: Op::Sqrt,
            a,
            b: None,
            c: None,
        }
    }
    fn fma(name: &'static str, a: u32, b: u32, c: u32) -> Self {
        Self {
            name,
            op: Op::Fma,
            a,
            b: Some(b),
            c: Some(c),
        }
    }
    /// Runtime operands prevent this reference from using the frontend's
    /// software evaluator or compile-time constant folding. `mul_add` specifies
    /// one fused rounding; the separate-order control below rounds twice.
    fn native(self) -> u32 {
        let a = black_box(f32::from_bits(self.a));
        let b = self.b.map(|x| black_box(f32::from_bits(x)));
        let c = self.c.map(|x| black_box(f32::from_bits(x)));
        black_box(match self.op {
            Op::Add => a + b.unwrap(),
            Op::Sub => a - b.unwrap(),
            Op::Mul => a * b.unwrap(),
            Op::Div => a / b.unwrap(),
            Op::Sqrt => a.sqrt(),
            Op::Fma => a.mul_add(b.unwrap(), c.unwrap()),
            // This fixture compares the gradual-underflow operations against
            // Rust f32. The native FTZ variants have separate boundary tests.
            Op::NativeMul | Op::NativeDiv | Op::NativeFma => {
                panic!("native FTZ operation requires a dedicated reference case")
            }
        })
        .to_bits()
    }
}

fn check_finite_case(case: Case) {
    let expected = case.native();
    assert!(
        f32::from_bits(expected).is_finite(),
        "{} escaped the admitted finite-result domain",
        case.name
    );
    let correct = operation_circuit(case.op, case.a, case.b, case.c, expected);
    correct.check().unwrap_or_else(|error| {
        panic!(
            "{} rejected native output {expected:08x} for a={:08x}, b={:?}, c={:?}: {error:?}",
            case.name, case.a, case.b, case.c
        )
    });
    // Toggling the significand's lowest bit selects an adjacent finite value
    // even at signed zero, subnormal boundaries and maximum finite magnitude.
    let wrong = expected ^ 1;
    assert!(f32::from_bits(wrong).is_finite());
    let altered = operation_circuit(case.op, case.a, case.b, case.c, wrong);
    assert!(
        altered.check().is_err(),
        "{} accepted adjacent one-ULP output {wrong:08x} instead of {expected:08x}",
        case.name
    );
}

#[test]
fn native_rounding_boundaries_signed_zero_subnormals_and_fma() {
    let cases = [
        Case::binary(
            "add exact halfway rounds to even",
            Op::Add,
            0x3f800000,
            0x33800000,
        ),
        Case::binary(
            "add halfway from odd significand",
            Op::Add,
            0x3f800001,
            0x33800000,
        ),
        Case::binary("add two negative zeros", Op::Add, 0x80000000, 0x80000000),
        Case::binary("add opposite signed zeros", Op::Add, 0x80000000, 0),
        Case::binary(
            "sub normal minus largest subnormal",
            Op::Sub,
            0x00800000,
            0x007fffff,
        ),
        Case::binary("sub exact cancellation", Op::Sub, 0x3f800001, 0x3f800001),
        Case::binary(
            "add maximum finite lower halfway",
            Op::Add,
            0x7f7fffff,
            0xf3000000,
        ),
        Case::binary("mul negative zero", Op::Mul, 0x80000000, 0x40000000),
        Case::binary(
            "mul minimum subnormal halfway to zero",
            Op::Mul,
            1,
            0x3f000000,
        ),
        Case::binary("mul odd subnormal halfway to even", Op::Mul, 3, 0x3f000000),
        Case::binary(
            "mul maximum finite by one half",
            Op::Mul,
            0x7f7fffff,
            0x3f000000,
        ),
        Case::binary("div negative zero", Op::Div, 0x80000000, 0x3f800000),
        Case::binary("div non-dyadic third", Op::Div, 0x3f800000, 0x40400000),
        Case::binary(
            "div normal into negative subnormal",
            Op::Div,
            0x00800000,
            0xc0000000,
        ),
        Case::binary("div two minimum subnormals", Op::Div, 1, 1),
        Case::binary(
            "div two maximum finite values",
            Op::Div,
            0x7f7fffff,
            0x7f7fffff,
        ),
        Case::sqrt("sqrt negative zero", 0x80000000),
        Case::sqrt("sqrt minimum subnormal", 1),
        Case::sqrt("sqrt minimum normal", 0x00800000),
        Case::sqrt("sqrt maximum finite", 0x7f7fffff),
        Case::fma(
            "fma rescued intermediate overflow",
            0x7f7fffff,
            0x40000000,
            0xff7fffff,
        ),
        Case::fma(
            "fma product cancellation retains low bits",
            0x3f800001,
            0x3f7ffffe,
            0xbf800000,
        ),
        Case::fma("fma subnormal tie before final rounding", 1, 0x3f000000, 1),
        Case::fma(
            "fma negative zero product and addend",
            0x80000000,
            0x40000000,
            0x80000000,
        ),
    ];
    // Independent fixed answers prevent an unexpected host FTZ/rounding mode
    // from silently redefining the intended IEEE boundary cases.
    assert_eq!(cases[0].native(), 0x3f800000);
    assert_eq!(cases[1].native(), 0x3f800002);
    assert_eq!(cases[2].native(), 0x80000000);
    assert_eq!(cases[4].native(), 1);
    assert_eq!(cases[8].native(), 0);
    assert_eq!(cases[9].native(), 2);
    assert_eq!(cases[20].native(), 0x7f7fffff);
    assert_eq!(cases[21].native(), 0xa8800000); // exactly -2^-46
    assert_eq!(cases[22].native(), 2);
    for case in cases {
        check_finite_case(case);
    }
}

#[test]
fn fused_results_are_not_separately_rounded_multiply_then_add() {
    // These three cases are already circuit-checked above. This independently
    // verifies that they actually distinguish the required operation order.
    for case in [
        Case::fma("cancellation", 0x3f800001, 0x3f7ffffe, 0xbf800000),
        Case::fma("subnormal", 1, 0x3f000000, 1),
        Case::fma("intermediate overflow", 0x7f7fffff, 0x40000000, 0xff7fffff),
    ] {
        let a = black_box(f32::from_bits(case.a));
        let b = black_box(f32::from_bits(case.b.unwrap()));
        let c = black_box(f32::from_bits(case.c.unwrap()));
        let product = black_box(a * b);
        let separate = black_box(product + c).to_bits();
        assert_ne!(
            case.native(),
            separate,
            "{} did not distinguish fused from separately rounded arithmetic",
            case.name
        );
        // In addition to a one-ULP mutant, reject the actual separate-order
        // output when it remains finite. Infinity is outside the domain.
        if f32::from_bits(separate).is_finite() {
            assert!(
                operation_circuit(Op::Fma, case.a, case.b, case.c, separate)
                    .check()
                    .is_err()
            );
        }
    }
}

#[test]
fn deterministic_finite_native_differential_samples() {
    // No dependency on the project's arithmetic reference or random generator.
    // Exponents 60..179 keep products/divisions finite while spanning signs,
    // significands, large exponent gaps and near-underflow multiplication.
    let mut state = 0x93d7_08a1u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let exponent = 60 + (state.rotate_left(7) % 120);
        (state & 0x807f_ffff) | (exponent << 23)
    };
    for _ in 0..3 {
        let (a, b, c) = (next(), next(), next());
        for case in [
            Case::binary("deterministic native add", Op::Add, a, b),
            Case::binary("deterministic native mul", Op::Mul, a, b),
            Case::binary("deterministic native div", Op::Div, a, b),
            Case::sqrt("deterministic native sqrt", a & 0x7fff_ffff),
            Case::fma("deterministic native fma", a, b, c),
        ] {
            check_finite_case(case);
        }
    }
}

#[test]
fn nonfinite_values_and_zero_denominators_are_rejected() {
    // Explicit domain checks only: non-finite arithmetic is not an admitted
    // numerical target, and these cases do not compare NaN payload semantics.
    for (case, claimed) in [
        (
            Case::binary("infinite input", Op::Add, 0x7f800000, 0x3f800000),
            0x7f800000,
        ),
        (
            Case::binary("finite overflow result", Op::Mul, 0x7f7fffff, 0x40000000),
            0x7f800000,
        ),
        (
            Case::binary("zero divided by zero", Op::Div, 0, 0),
            0x7fc00000,
        ),
        (
            Case::binary("nonzero divided by zero", Op::Div, 0x3f800000, 0),
            0x7f800000,
        ),
        (
            Case::binary("NaN input", Op::Add, 0x7fc00000, 0x3f800000),
            0x7fc00000,
        ),
    ] {
        assert!(
            operation_circuit(case.op, case.a, case.b, case.c, claimed)
                .check()
                .is_err(),
            "{} was accepted",
            case.name
        );
    }
}
