//! Arithmetic and approval checks only; this target launches no proof job.
use ark_ff::One;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    goldilocks::Goldilocks as B,
    hash_pcs::LigeroCommitment,
    private_training::{compiled_forward as forward, compiled_layer as layer},
};
const UNIT: [u16; 3] = [0x3f80; 3];

fn decode(code: u8) -> f32 {
    let e = i32::from((code & 127) >> 3);
    let f = f64::from(code & 7);
    let value = if e == 0 {
        f * 2.0f64.powi(-9)
    } else {
        (1.0 + f / 8.0) * 2.0f64.powi(e - 7)
    };
    if code & 128 == 0 {
        value as f32
    } else {
        -(value as f32)
    }
}
fn bf16(raw: u32) -> u16 {
    if raw & 0x7fff_ffff == 0 {
        return 0;
    }
    ((raw.wrapping_add(0x7fff + ((raw >> 16) & 1))) >> 16) as u16
}
fn oracle(input: &[u8], weights: &[u8], wrong_transpose: bool) -> Vec<u16> {
    let mut output = Vec::new();
    for row in 0..8 {
        for column in 0..16 {
            let mut sum = 0f32;
            for k in 0..32 {
                let index = if wrong_transpose {
                    k * 16 + column
                } else {
                    column * 32 + k
                };
                sum += decode(input[row * 32 + k]) * decode(weights[index]);
            }
            output.push(bf16(sum.to_bits()));
        }
    }
    output
}
fn terms(terms: &[(u8, u8)]) -> (Vec<u8>, Vec<u8>) {
    let mut x = vec![0; 256];
    let mut w = vec![0; 512];
    for row in 0..8 {
        for (k, &(a, _)) in terms.iter().enumerate() {
            x[row * 32 + k] = a;
        }
    }
    for column in 0..16 {
        for (k, &(_, b)) in terms.iter().enumerate() {
            w[column * 32 + k] = b;
        }
    }
    (x, w)
}
fn pattern() -> (Vec<u8>, Vec<u8>) {
    let x = (0..256)
        .map(|i| (((i / 32) * 3 + (i % 32) * 5) % 7 + 1) as u8)
        .collect();
    let w = (0..512)
        .map(|i| (((i / 32) * 5 + (i % 32) * 3) % 7 + 1) as u8)
        .collect();
    (x, w)
}
fn statement() -> layer::Statement {
    layer::Statement::new(
        [0x64; 32],
        std::array::from_fn(|index| Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([index as u8 + 1; 32], true),
        }),
    )
    .unwrap()
}

#[test]
fn all128_outputs_and_all32_terms_match_independent_fp32_bf16_oracle() {
    let (x, w) = pattern();
    let expected = oracle(&x, &w, false);
    let compiled = forward::compile_claim(&x, &w, &UNIT, &expected).unwrap();
    compiled.circuit.check().unwrap();
    assert_eq!(compiled.output, expected);
    assert_eq!(compiled.integer_sums.len(), 128);
    assert_eq!(
        compiled
            .groups
            .iter()
            .map(|g| g.1.len())
            .collect::<Vec<_>>(),
        vec![256, 512, 3, 128]
    );
    let mut last_x = vec![0; 256];
    let mut last_w = vec![0; 512];
    for row in 0..8 {
        last_x[row * 32 + 31] = 1;
    }
    for column in 0..16 {
        last_w[column * 32 + 31] = 1;
    }
    let last = forward::compile(&last_x, &last_w, &UNIT).unwrap();
    assert_eq!(last.integer_sums, vec![1; 128]);
    assert_eq!(last.output, vec![0x3680; 128]); // 2^-18, normal in BF16.
    assert!(matches!(
        forward::compile_claim(&last_x, &last_w, &UNIT, &[0; 128]),
        Err(forward::Error::Circuit)
    ));
}

#[test]
fn maximum_positive_negative_and_exact_cancellation_are_constrained() {
    for (x_code, expected) in [(0x48, 0x4280), (0xc8, 0xc280)] {
        let x = vec![x_code; 256];
        let w = vec![0x30; 512];
        let c = forward::compile(&x, &w, &UNIT).unwrap();
        assert_eq!(c.output, vec![expected; 128]);
        assert_eq!(
            c.integer_sums.iter().map(|s| s.unsigned_abs()).max(),
            Some(1 << 24)
        );
        assert_eq!(c.output, oracle(&x, &w, false));
    }
    let (x, w) = terms(&[(0x30, 1), (0xb0, 1)]);
    let c = forward::compile(&x, &w, &UNIT).unwrap();
    assert_eq!(c.integer_sums, vec![0; 128]);
    assert_eq!(c.output, vec![0; 128]);
    let mut bad = vec![0; 128];
    bad[0] = 0x8000;
    assert!(matches!(
        forward::compile_claim(&x, &w, &UNIT, &bad),
        Err(forward::Error::Circuit)
    ));
}

#[test]
fn negative_fp8_zero_products_still_produce_canonical_positive_output_zero() {
    let c = forward::compile(&[0x80; 256], &[0x00; 512], &UNIT).unwrap();
    assert_eq!(c.integer_sums, vec![0; 128]);
    assert_eq!(c.output, vec![0; 128]);
    assert!(matches!(
        forward::compile_claim(&[0x80; 256], &[0x00; 512], &UNIT, &[0x8000; 128]),
        Err(forward::Error::Circuit)
    ));
}

#[test]
fn bf16_midpoints_ties_even_and_power_of_two_lower_gap_are_proved() {
    for (parts, sum, expected) in [
        (vec![(0x30, 1), (1, 1)], 257, 0x3a80),
        (vec![(0x30, 1), (3, 1)], 259, 0x3a82),
        (vec![(0x30, 1), (0x2f, 1), (0x0f, 1)], 511, 0x3b00),
    ] {
        let (x, w) = terms(&parts);
        let c = forward::compile(&x, &w, &UNIT).unwrap();
        assert_eq!(c.integer_sums, vec![sum; 128]);
        assert_eq!(c.output, vec![expected; 128]);
        assert_eq!(c.output, oracle(&x, &w, false));
        let mut wrong = c.output.clone();
        wrong[0] = expected + 1;
        assert!(matches!(
            forward::compile_claim(&x, &w, &UNIT, &wrong),
            Err(forward::Error::Circuit)
        ));
        let negative = x.iter().map(|v| v | 128).collect::<Vec<_>>();
        let c = forward::compile(&negative, &w, &UNIT).unwrap();
        assert_eq!(c.output, vec![expected | 0x8000; 128]);
        assert_eq!(c.output, oracle(&negative, &w, false));
    }
}

#[test]
fn powers_of_two_and_smallest_nonzero_grid_value_have_no_bf16_underflow() {
    // The smallest nonzero product is2^-18, far above BF16 subnormals. This
    // domain therefore needs no nonzero BF16-underflow branch.
    let mut x = vec![0; 256];
    let mut w = vec![0; 512];
    for (row, code) in [1, 2, 4, 8, 0x10, 0x20, 0x30, 0x48].into_iter().enumerate() {
        x[row * 32] = code;
    }
    for column in 0..16 {
        w[column * 32] = if column == 15 { 0x30 } else { 1 };
    }
    let c = forward::compile(&x, &w, &UNIT).unwrap();
    assert_eq!(c.output, oracle(&x, &w, false));
    assert!(c.output.iter().all(|&raw| raw > 0 && raw & 0x7f80 != 0));
    assert_eq!(c.output[0], 0x3680);
}

#[test]
fn coherent_transpose_adjacent_infinite_nan_and_over_max_claims_fail() {
    let (x, w) = pattern();
    let expected = oracle(&x, &w, false);
    let transposed = oracle(&x, &w, true);
    assert_ne!(expected, transposed);
    assert!(matches!(
        forward::compile_claim(&x, &w, &UNIT, &transposed),
        Err(forward::Error::Circuit)
    ));
    for claim in [expected[0] + 1, 0x7f80, 0x7fc0, 0xffff] {
        let mut wrong = expected.clone();
        wrong[0] = claim;
        assert!(matches!(
            forward::compile_claim(&x, &w, &UNIT, &wrong),
            Err(forward::Error::Circuit)
        ));
    }
    let mut wrong = vec![0x4280; 128];
    wrong[0] = 0x4281;
    assert!(matches!(
        forward::compile_claim(&[0x48; 256], &[0x30; 512], &UNIT, &wrong),
        Err(forward::Error::Circuit)
    ));
}

#[test]
fn true_operand_bounds_and_every_compute_scale_are_constrained() {
    for code in [0x49, 0xc9, 0x7f, 0xff] {
        let mut x = vec![0; 256];
        x[0] = code;
        assert!(matches!(
            forward::compile(&x, &[0; 512], &UNIT),
            Err(forward::Error::Circuit)
        ));
    }
    for code in [0x31, 0xb1, 0x7f, 0xff] {
        let mut w = vec![0; 512];
        w[0] = code;
        assert!(matches!(
            forward::compile(&[0; 256], &w, &UNIT),
            Err(forward::Error::Circuit)
        ));
    }
    for index in 0..3 {
        let mut changed = UNIT;
        changed[index] = 0x3f81;
        assert!(matches!(
            forward::compile(&[0; 256], &[0; 512], &changed),
            Err(forward::Error::Circuit)
        ));
    }
    assert!(matches!(
        forward::compile(&[0; 255], &[0; 512], &UNIT),
        Err(forward::Error::Shape)
    ));
    assert!(matches!(
        forward::compile_claim(&[0; 256], &[0; 512], &UNIT, &[0; 127]),
        Err(forward::Error::Shape)
    ));
}

#[test]
fn approved_program_does_not_depend_on_signs_exponents_or_rounding_hints() {
    let (program, groups) = forward::approved().unwrap();
    let (x, w) = pattern();
    let c = forward::compile(&x, &w, &UNIT).unwrap();
    assert_eq!(c.circuit.program, program);
    assert_eq!(c.groups, groups);
    let c = forward::compile(&[0xc8; 256], &[0x30; 512], &UNIT).unwrap();
    assert_eq!(c.circuit.program, program);
    assert_eq!(c.groups, groups);
    assert!(!program.byte_queries.is_empty());
}

#[test]
fn boundary_and_auxiliary_tampering_is_rejected() {
    let (x, w) = pattern();
    let compiled = forward::compile(&x, &w, &UNIT).unwrap();
    for group in 0..4 {
        let mut bad = compiled.circuit.clone();
        bad.witness[compiled.groups[group].1[0]] += B::one();
        assert!(bad.check().is_err());
    }
    let mut bad = compiled.circuit.clone();
    bad.witness[compiled.circuit.program.byte_queries[0]] = B::from(256u64);
    assert!(bad.check().is_err());
}

#[test]
fn exact_four_roots_and_domain_context_are_verifier_owned() {
    let original = statement();
    let roots = forward::expected_roots(&original).unwrap();
    for (i, role) in forward::ROLES.into_iter().enumerate() {
        assert_eq!(
            roots[i].commitment.root,
            layer::root(&original, role).unwrap().commitment.root
        );
    }
    let context = forward::context(&original).unwrap();
    assert_eq!(context.len(), 32);
    let mut changed = original.clone();
    changed.run[0] ^= 1;
    assert_ne!(forward::context(&changed).unwrap(), context);
    changed = original.clone();
    changed.boundaries[layer::Role::NextMasterFp32 as usize]
        .root
        .commitment
        .root = [0xee; 32];
    assert_ne!(forward::context(&changed).unwrap(), context);
    changed = original.clone();
    changed.profile[0] ^= 1;
    assert_eq!(forward::context(&changed), Err(forward::Error::Statement));
    assert!(layer::verify_full_layer(&original).is_err());
}
