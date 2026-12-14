//! Exact FP32/FTZ coordinate arithmetic tests. These do not generate proofs,
//! certify the global norm or authenticate a complete512-coordinate handoff.
use ark_ff::One;
use zkml_reduction::{
    adamw_ssa::{compiled_optimizer as optimizer, Op},
    goldilocks::Goldilocks as B,
};

fn clean(value: f32) -> f32 {
    let raw = value.to_bits();
    f32::from_bits(if (raw >> 23) & 255 == 0 {
        raw & (1u32 << 31)
    } else {
        raw
    })
}
fn add(a: f32, b: f32) -> f32 {
    clean(clean(a) + clean(b))
}
fn mul(a: f32, b: f32) -> f32 {
    clean(clean(a) * clean(b))
}
fn div(a: f32, b: f32) -> f32 {
    clean(clean(a) / clean(b))
}
fn fma(a: f32, b: f32, c: f32) -> f32 {
    clean(clean(a).mul_add(clean(b), clean(c)))
}
fn sqrt(a: f32) -> f32 {
    clean(clean(a).sqrt())
}
fn spec() -> optimizer::BatchSpec {
    optimizer::BatchSpec {
        first_coordinate: 0,
        count: 1,
    }
}
fn input(w: u32, g: u32, norm: u32) -> optimizer::BatchInput {
    optimizer::BatchInput {
        weights: vec![w],
        gradients: vec![g],
        m0: vec![0],
        v0: vec![0],
        norm,
        count0: 0,
    }
}
fn native(input: &optimizer::BatchInput) -> optimizer::BatchOutput {
    let norm = f32::from_bits(input.norm);
    let inv1 = div(1.0, add(1.0, -0.9f32));
    let inv2 = div(1.0, add(1.0, -0.95f32));
    let mut result = optimizer::BatchOutput {
        clipped: vec![],
        m1: vec![],
        v1: vec![],
        update: vec![],
        weights1: vec![],
        count1: 1,
    };
    for i in 0..input.weights.len() {
        let g = f32::from_bits(input.gradients[i]);
        let w = f32::from_bits(input.weights[i]);
        let q = if norm < 1.0 { g } else { div(g, norm) };
        let m = fma(0.1, q, f32::from_bits(input.m0[i]));
        let v = fma(0.05, mul(q, q), f32::from_bits(input.v0[i]));
        let mh = mul(m, inv1);
        let vh = mul(v, inv2);
        let ratio = div(mh, add(sqrt(vh), 1e-8));
        let direction = fma(0.1, w, ratio);
        result.clipped.push(q.to_bits());
        result.m1.push(m.to_bits());
        result.v1.push(v.to_bits());
        result.update.push(mul(-0.0006, direction).to_bits());
        result.weights1.push(fma(-0.0006, direction, w).to_bits());
    }
    result
}

#[test]
fn ftz_operands_results_and_zero_signs_are_enforced_by_actual_gates() {
    for (op, a, b, c, expected) in [
        (Op::Mul, 1, Some(0x3f800000), None, 0),
        (Op::Mul, 0x80000001, Some(0x3f800000), None, 0x80000000),
        (Op::Mul, 0x00800000, Some(0x3f000000), None, 0),
        (Op::Mul, 0x80800000, Some(0x3f000000), None, 0x80000000),
        (
            Op::Fma,
            0x80000000,
            Some(0x3f800000),
            Some(0x80000000),
            0x80000000,
        ),
        (Op::Fma, 0x80000000, Some(0x3f800000), Some(0), 0),
    ] {
        assert_eq!(optimizer::execute_operation(op, a, b, c).unwrap(), expected);
        optimizer::operation_circuit(op, a, b, c, expected)
            .unwrap()
            .check()
            .unwrap();
        assert!(optimizer::operation_circuit(op, a, b, c, expected ^ 1).is_err());
    }
}

#[test]
fn fma_has_one_rounding_and_never_flushes_an_unrounded_internal_product() {
    let (a, b, c) = (0x3f800001, 0x3f7ffffe, (-1f32).to_bits());
    let expected = f32::from_bits(a)
        .mul_add(f32::from_bits(b), f32::from_bits(c))
        .to_bits();
    assert_eq!(expected, 0xa8800000);
    assert_ne!(
        (f32::from_bits(a) * f32::from_bits(b) + f32::from_bits(c)).to_bits(),
        expected
    );
    optimizer::operation_circuit(Op::Fma, a, Some(b), Some(c), expected).unwrap();
    assert!(optimizer::operation_circuit(Op::Fma, a, Some(b), Some(c), 0).is_err());
    // The exact product is subnormal, but the final fused result is normal.
    let expected = 0x00c00000;
    optimizer::operation_circuit(
        Op::Fma,
        0x00800000,
        Some(0x3f000000),
        Some(0x00800000),
        expected,
    )
    .unwrap();
    assert_eq!(
        fma(f32::from_bits(0x00800000), 0.5, f32::from_bits(0x00800000)).to_bits(),
        expected
    );
    assert_ne!(
        add(
            mul(f32::from_bits(0x00800000), 0.5),
            f32::from_bits(0x00800000)
        )
        .to_bits(),
        expected
    );
}

#[test]
fn finite_arithmetic_domain_and_operation_arity_remain_strict() {
    assert!(optimizer::operation_circuit(Op::Mul, 0x7f800000, Some(0), None, 0).is_err());
    assert!(optimizer::operation_circuit(Op::Div, 0, Some(0), None, 0).is_err());
    assert!(optimizer::operation_circuit(Op::Sqrt, (-1f32).to_bits(), None, None, 0).is_err());
    assert!(optimizer::execute_operation(Op::Fma, 0, None, None).is_err());
    assert!(optimizer::operation_circuit(Op::Add, 0, None, None, 0).is_err());
}

#[test]
fn public_bias_reciprocals_match_the_frozen_literal_operation_order() {
    let actual = optimizer::bias_reciprocals().unwrap();
    assert_eq!(
        actual,
        [
            div(1.0, add(1.0, -0.9f32)).to_bits(),
            div(1.0, add(1.0, -0.95f32)).to_bits()
        ]
    );
    assert_ne!(actual[0], 10f32.to_bits());
    assert_ne!(actual[1], 20f32.to_bits());
}

#[test]
fn complete_coordinate_matches_independent_native_fma_ftz_recipe() {
    for input in [
        input(0x3e800000, 0x3f800000, 0x40000000),
        input(0xbe800000, 0xc0000000, 0x40800000),
        input(0x3f000000, 0xbf800000, 0x3f800000),
        input(0x00800000, 0, 0),
    ] {
        let expected = native(&input);
        assert_eq!(optimizer::execute_batch(spec(), &input).unwrap(), expected);
        let compiled = optimizer::compile_batch_claim(spec(), &input, &expected).unwrap();
        assert_eq!(compiled.output, expected);
        compiled.circuit.check().unwrap();
        assert_eq!(compiled.packed_values().len(), 12);
        assert_eq!(compiled.argument_groups()[0].1, compiled.packed_wires);
    }
    let input = input(0x3f000000, 0xbf800000, 0x3f800000);
    let next = optimizer::execute_batch(spec(), &input).unwrap().weights1[0];
    assert!(
        f32::from_bits(next) > 0.5,
        "the updated master must not inherit the initial .5 bound"
    );
}

#[test]
fn original_tiny_masters_stay_raw_and_ftz_is_only_an_arithmetic_rule() {
    for raw in [
        1, 0x007fffff, 0x00800000, 0x01000000, 0x04000000, 0x80000001, 0x80000000,
    ] {
        let input = input(raw, 0, 0);
        let expected = native(&input);
        let compiled = optimizer::compile_batch(spec(), &input).unwrap();
        assert_eq!(compiled.output, expected);
        assert_eq!(compiled.packed_values()[0], raw);
        assert_eq!(
            compiled.circuit.witness[compiled.packed_wires[0]],
            B::from(raw)
        );
    }
    assert_eq!(
        optimizer::execute_batch(spec(), &input(0x00800000, 0, 0))
            .unwrap()
            .weights1[0],
        0x00800000
    );
    assert_eq!(
        optimizer::execute_batch(spec(), &input(1, 0, 0))
            .unwrap()
            .weights1[0],
        0
    );
    assert_eq!(
        optimizer::execute_batch(spec(), &input(0x80000001, 0, 0))
            .unwrap()
            .weights1[0],
        0x80000000
    );
    // Returned Mul rounds to a subnormal and is flushed, while the fused
    // product inside the next-master FMA still changes the normal master.
    let tiny = input(0x04000000, 0, 0);
    let expected = native(&tiny);
    assert_eq!(expected.update[0], 0x80000000);
    assert_ne!(expected.weights1[0], tiny.weights[0]);
    let mut separate_update = expected.clone();
    separate_update.weights1[0] = tiny.weights[0];
    assert!(optimizer::compile_batch_claim(spec(), &tiny, &separate_update).is_err());
}

#[test]
fn zero_clipping_is_safe_and_the_unclipped_raw_gradient_is_preserved() {
    for gradient in [0, 0x00010000, 0x80010000, 0x3f000000] {
        let input = input(0x3e800000, gradient, 0);
        let compiled = optimizer::compile_batch(spec(), &input).unwrap();
        assert_eq!(compiled.output, native(&input));
        assert_eq!(compiled.output.clipped[0], gradient);
        assert_eq!(
            *compiled.packed_values().last().unwrap(),
            1,
            "optimizer count is raw integer1, not FP32 one"
        );
    }
}

#[test]
fn coherent_wrong_coordinate_claims_fail_without_changing_the_equations() {
    let input = input(0x3e800000, 0x3f800000, 0x40000000);
    let expected = native(&input);
    for field in 0..6 {
        let mut bad = expected.clone();
        match field {
            0 => bad.clipped[0] ^= 1,
            1 => bad.m1[0] ^= 1,
            2 => bad.v1[0] ^= 1,
            3 => bad.update[0] ^= 1,
            4 => bad.weights1[0] ^= 1,
            _ => bad.count1 = 0x3f800000,
        }
        assert!(optimizer::compile_batch_claim(spec(), &input, &bad).is_err());
    }
}

#[test]
fn input_domain_fresh_state_and_scalar_count_are_actual_constraints() {
    let original = input(0x3e800000, 0x3f000000, 0x3f800000);
    let expected = native(&original);
    let mut bad = original.clone();
    bad.weights[0] = 0x3f000001;
    assert!(optimizer::compile_batch_claim(spec(), &bad, &expected).is_err());
    let mut bad = original.clone();
    bad.gradients[0] = 0x3f000001;
    assert!(optimizer::compile_batch_claim(spec(), &bad, &expected).is_err());
    let mut bad = original.clone();
    bad.gradients[0] = 0x41010000;
    assert!(optimizer::compile_batch_claim(spec(), &bad, &expected).is_err());
    let mut bad = original.clone();
    bad.gradients[0] = 0x80000000;
    assert!(optimizer::compile_batch_claim(spec(), &bad, &expected).is_err());
    for field in 0..3 {
        let mut bad = original.clone();
        match field {
            0 => bad.m0[0] = 1,
            1 => bad.v0[0] = 0x80000000,
            _ => bad.count0 = 1,
        }
        assert!(optimizer::compile_batch_claim(spec(), &bad, &expected).is_err());
    }
    for raw in [0x80000000, 0x43800001, 0x7f800000, 0x7fc00000] {
        let mut bad = original.clone();
        bad.norm = raw;
        assert!(optimizer::compile_batch_claim(spec(), &bad, &expected).is_err());
    }
    assert!(optimizer::BatchSpec {
        first_coordinate: 512,
        count: 1
    }
    .validate()
    .is_err());
    assert!(optimizer::BatchSpec {
        first_coordinate: 0,
        count: 0
    }
    .validate()
    .is_err());
}

#[test]
fn packed_order_approval_and_witness_constraints_do_not_depend_on_private_values() {
    let (program, groups) = optimizer::approved(spec()).unwrap();
    let input = input(0xbe800000, 0xbf800000, 0x40000000);
    let compiled = optimizer::compile_batch(spec(), &input).unwrap();
    assert_eq!(compiled.circuit.program, program);
    assert_eq!(compiled.argument_groups(), groups);
    let values = compiled.packed_values();
    assert_eq!(&values[..4], &[input.weights[0], input.gradients[0], 0, 0]);
    assert_eq!(&values[9..], &[input.norm, 0, 1]);
    assert_eq!(
        optimizer::PACKED_ORDER,
        ["w", "g", "m0", "v0", "q", "m1", "v1", "u", "w1", "norm", "count0", "count1"]
    );
    let other = optimizer::BatchSpec {
        first_coordinate: 1,
        count: 1,
    };
    let (other_program, _) = optimizer::approved(other).unwrap();
    assert_ne!(other_program.digest(), program.digest());
    for &wire in &compiled.packed_wires {
        let mut bad = compiled.circuit.clone();
        bad.witness[wire] += B::one();
        assert!(bad.check().is_err());
    }
    let mut bad = compiled.circuit.clone();
    bad.witness[program.byte_queries[0]] = B::from(256u64);
    assert!(bad.check().is_err());
}
