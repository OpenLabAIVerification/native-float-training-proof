//! Numerical circuit checks, not cryptographic proof or GPU-equivalence claims.
use zkml_reduction::adamw_ssa::{Op, RangeMode, operation_circuit_with_range_mode};

#[test]
fn byte_lookup_relation_keeps_ieee_rounding_subnormals_and_fused_operations() {
    // Independently specified binary32 answers, including values that cannot
    // be represented on the old F40 master grid.
    for (op, a, b, c, expected) in [
        (Op::Mul, 0x3fc00000, Some(0x40000000), None, 0x40400000), // 1.5 * 2 = 3
        (Op::Add, 0x3f800000, Some(0x33800000), None, 0x3f800000), // tie to even
        (Op::Add, 0x3f800000, Some(0x34400000), None, 0x3f800002),
        (Op::Mul, 1, Some(0x3f000000), None, 0), // subnormal tie to zero
        (Op::Sqrt, 2, None, None, 0x1a800000),   // sqrt(2^-148) = 2^-74
        (Op::Div, 0x80000000, Some(0x3f800000), None, 0x80000000),
        (
            Op::Fma,
            0x7f7fffff,
            Some(0x40000000),
            Some(0xff7fffff),
            0x7f7fffff,
        ),
    ] {
        let good =
            operation_circuit_with_range_mode(op, a, b, c, expected, RangeMode::ByteLookupGkr);
        good.check().unwrap();
        let wrong =
            operation_circuit_with_range_mode(op, a, b, c, expected ^ 1, RangeMode::ByteLookupGkr);
        assert!(
            wrong.check().is_err(),
            "operation at input 0x{a:08x} accepted an altered rounded result"
        );
    }
}
