//! Pinned custom-VJP arithmetic tests, not proof jobs or a derivative of FP8
//! rounding. Public seed decoding and FP32 dot/BF16 oracle are independent of
//! the integer witness helpers used by the circuit.
use ark_ff::One;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    goldilocks::Goldilocks as B,
    hash_pcs::LigeroCommitment,
    private_training::{argument, compiled_backward as backward, compiled_layer as layer},
};
const UNIT: [u16; 3] = [0x3f80; 3];
fn e4(code: u8) -> f32 {
    let exponent = i32::from((code & 127) >> 3);
    let fraction = f64::from(code & 7);
    let value = if exponent == 0 {
        fraction * 2.0f64.powi(-9)
    } else {
        (1.0 + fraction / 8.0) * 2.0f64.powi(exponent - 7)
    };
    if code & 128 == 0 {
        value as f32
    } else {
        -(value as f32)
    }
}
fn e5(code: u8) -> f32 {
    let exponent = i32::from((code & 127) >> 2);
    let fraction = f64::from(code & 3);
    let value = if exponent == 0 {
        fraction * 2.0f64.powi(-16)
    } else {
        (1.0 + fraction / 4.0) * 2.0f64.powi(exponent - 15)
    };
    if code & 128 == 0 {
        value as f32
    } else {
        -(value as f32)
    }
}
fn bf16(value: f32) -> u16 {
    let raw = value.to_bits();
    if raw & 0x7fff_ffff == 0 {
        return 0;
    }
    (raw.wrapping_add(0x7fff + ((raw >> 16) & 1)) >> 16) as u16
}
fn oracle(
    input: &[u8],
    weights: &[u8],
    transpose: bool,
    raw_seed: bool,
) -> (Vec<u16>, Vec<u16>, Vec<u32>) {
    let seed = if raw_seed {
        layer::fixed_seed_bf16().map(|raw| f32::from_bits(u32::from(raw) << 16))
    } else {
        layer::fixed_seed_e5m2().map(e5)
    };
    let mut dx = Vec::new();
    for row in 0..8 {
        for k in 0..32 {
            let mut sum = 0f32;
            for n in 0..16 {
                let index = if transpose { k * 16 + n } else { n * 32 + k };
                sum += seed[row * 16 + n] * e4(weights[index]);
            }
            dx.push(bf16(sum));
        }
    }
    let mut dw = Vec::new();
    for n in 0..16 {
        for k in 0..32 {
            let mut sum = 0f32;
            for row in 0..8 {
                let index = if transpose { k * 8 + row } else { row * 32 + k };
                sum += seed[row * 16 + n] * e4(input[index]);
            }
            dw.push(bf16(sum));
        }
    }
    let stored = dw.iter().map(|&raw| u32::from(raw) << 16).collect();
    (dx, dw, stored)
}
fn pattern() -> (Vec<u8>, Vec<u8>) {
    let input = (0..256)
        .map(|i| {
            ((((i / 32) * 3 + (i % 32) * 5) % 7 + 1) as u8) | if i % 11 == 0 { 128 } else { 0 }
        })
        .collect();
    let weights = (0..512)
        .map(|i| {
            ((((i / 32) * 5 + (i % 32) * 3) % 7 + 1) as u8) | if i % 13 == 0 { 128 } else { 0 }
        })
        .collect();
    (input, weights)
}
fn statement() -> layer::Statement {
    layer::Statement::new(
        [0x66; 32],
        std::array::from_fn(|i| Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([i as u8 + 1; 32], true),
        }),
    )
    .unwrap()
}

#[test]
fn all768_outputs_and_stored_fp32_expansions_match_independent_oracle() {
    let (input, weights) = pattern();
    let (dx, dw, stored) = oracle(&input, &weights, false, false);
    let c = backward::compile_claim(&input, &weights, &UNIT, &dx, &dw, &stored).unwrap();
    c.circuit.check().unwrap();
    assert_eq!(c.input_gradient, dx);
    assert_eq!(c.local_weight_gradient, dw);
    assert_eq!(c.weight_gradient, stored);
    assert_eq!(
        c.groups.iter().map(|g| g.1.len()).collect::<Vec<_>>(),
        vec![256, 512, 3, 256, 512, 512]
    );
    assert!(c.integer_dx.iter().all(|s| s.unsigned_abs() <= 1 << 16));
    assert!(c.integer_dw.iter().all(|s| s.unsigned_abs() <= 1 << 18));
    for (local, wide) in c.local_weight_gradient.iter().zip(&c.weight_gradient) {
        assert_eq!(u32::from(*local) << 16, *wide);
    }
}

#[test]
fn seed_uses_pinned_e5m2_values_rather_than_unquantized_loss_coefficients() {
    let units = backward::fixed_seed_units64().unwrap();
    assert_eq!(units[0], -16); // BF16 seed is-15/64, E5M2 rounds to-1/4.
    for (code, unit) in layer::fixed_seed_e5m2().into_iter().zip(units) {
        assert_eq!(e5(code), unit as f32 / 64.0);
    }
    let mut input = vec![0; 256];
    let mut weights = vec![0; 512];
    input[0] = 1;
    weights[0] = 1;
    let expected = oracle(&input, &weights, false, false);
    let raw = oracle(&input, &weights, false, true);
    assert_ne!(expected.0, raw.0);
    assert_ne!(expected.1, raw.1);
    let c = backward::compile(&input, &weights, &UNIT).unwrap();
    assert_eq!(c.input_gradient, expected.0);
    assert!(matches!(
        backward::compile_claim(&input, &weights, &UNIT, &raw.0, &raw.1, &raw.2),
        Err(backward::Error::Circuit)
    ));
}

#[test]
fn final_contraction_indices_are_not_omitted() {
    let mut input = vec![0; 256];
    let mut weights = vec![0; 512];
    input[255] = 1;
    weights[511] = 1;
    let expected = oracle(&input, &weights, false, false);
    let c = backward::compile(&input, &weights, &UNIT).unwrap();
    assert_eq!(c.input_gradient, expected.0);
    assert_eq!(c.local_weight_gradient, expected.1);
    assert_ne!(c.input_gradient[255], 0);
    assert_ne!(c.local_weight_gradient[511], 0);
    let mut dx = expected.0.clone();
    dx[255] = 0;
    assert!(matches!(
        backward::compile_claim(&input, &weights, &UNIT, &dx, &expected.1, &expected.2),
        Err(backward::Error::Circuit)
    ));
    let mut dw = expected.1.clone();
    let mut stored = expected.2.clone();
    dw[511] = 0;
    stored[511] = 0;
    assert!(matches!(
        backward::compile_claim(&input, &weights, &UNIT, &expected.0, &dw, &stored),
        Err(backward::Error::Circuit)
    ));
}

#[test]
fn dx_and_dw_midpoint_ties_negative_symmetry_and_binade_boundary_are_proved() {
    for (extra, expected) in [(1, 0x3c00), (3, 0x3c02)] {
        let mut input = vec![0; 256];
        let mut weights = vec![0; 512];
        for k in 0..32 {
            input[1 * 32 + k] = 0xb0;
            input[7 * 32 + k] = extra;
            weights[5 * 32 + k] = 0xb0;
            weights[8 * 32 + k] = extra;
        }
        let c = backward::compile(&input, &weights, &UNIT).unwrap();
        assert_eq!(c.input_gradient[32], expected);
        assert_eq!(c.local_weight_gradient[5 * 32], expected);
        let correct = oracle(&input, &weights, false, false);
        assert_eq!(c.input_gradient, correct.0);
        assert_eq!(c.local_weight_gradient, correct.1);
        let negative_input = input.iter().map(|code| code ^ 128).collect::<Vec<_>>();
        let negative_weights = weights.iter().map(|code| code ^ 128).collect::<Vec<_>>();
        let neg = backward::compile(&negative_input, &negative_weights, &UNIT).unwrap();
        assert_eq!(neg.input_gradient[32], expected | 0x8000);
        assert_eq!(neg.local_weight_gradient[5 * 32], expected | 0x8000);
        let mut dx = correct.0.clone();
        dx[32] = expected + 1;
        assert!(matches!(
            backward::compile_claim(&input, &weights, &UNIT, &dx, &correct.1, &correct.2),
            Err(backward::Error::Circuit)
        ));
        let mut dw = correct.1.clone();
        let mut stored = correct.2.clone();
        dw[5 * 32] = expected + 1;
        stored[5 * 32] = u32::from(expected + 1) << 16;
        assert!(matches!(
            backward::compile_claim(&input, &weights, &UNIT, &correct.0, &dw, &stored),
            Err(backward::Error::Circuit)
        ));
    }
    let input = vec![0; 256];
    let mut weights = vec![0; 512];
    for k in 0..32 {
        weights[5 * 32 + k] = 0xb0;
        weights[8 * 32 + k] = 0x2f;
        weights[11 * 32 + k] = 5;
    }
    let c = backward::compile(&input, &weights, &UNIT).unwrap();
    assert_eq!(c.integer_dx[32], 511);
    assert_eq!(c.input_gradient[32], 0x3c80);
}

#[test]
fn zero_and_negative_zero_products_produce_positive_zero_gradients() {
    let c = backward::compile(&[0x80; 256], &[0x80; 512], &UNIT).unwrap();
    assert_eq!(c.input_gradient, vec![0; 256]);
    assert_eq!(c.local_weight_gradient, vec![0; 512]);
    assert_eq!(c.weight_gradient, vec![0; 512]);
    let mut dx = vec![0; 256];
    dx[0] = 0x8000;
    assert!(matches!(
        backward::compile_claim(&[0; 256], &[0; 512], &UNIT, &dx, &[0; 512], &[0; 512]),
        Err(backward::Error::Circuit)
    ));
    let mut dw = vec![0; 512];
    dw[0] = 0x8000;
    let mut stored = vec![0; 512];
    stored[0] = 0x80000000;
    assert!(matches!(
        backward::compile_claim(&[0; 256], &[0; 512], &UNIT, &[0; 256], &dw, &stored),
        Err(backward::Error::Circuit)
    ));
}

#[test]
fn coherent_wrong_transposes_and_non_bf16_stored_fp32_words_are_rejected() {
    let (input, weights) = pattern();
    let expected = oracle(&input, &weights, false, false);
    let wrong = oracle(&input, &weights, true, false);
    assert_ne!(expected.0, wrong.0);
    assert_ne!(expected.1, wrong.1);
    assert!(matches!(
        backward::compile_claim(&input, &weights, &UNIT, &wrong.0, &wrong.1, &wrong.2),
        Err(backward::Error::Circuit)
    ));
    for changed in [expected.2[0] ^ 1, expected.2[0] ^ (1 << 31), 0x7f800000] {
        let mut stored = expected.2.clone();
        stored[0] = changed;
        assert!(matches!(
            backward::compile_claim(&input, &weights, &UNIT, &expected.0, &expected.1, &stored),
            Err(backward::Error::Circuit)
        ));
    }
    for changed in [0x7f80, 0x7fc0, expected.0[0] ^ 1] {
        let mut dx = expected.0.clone();
        dx[0] = changed;
        assert!(matches!(
            backward::compile_claim(&input, &weights, &UNIT, &dx, &expected.1, &expected.2),
            Err(backward::Error::Circuit)
        ));
    }
}

#[test]
fn operand_extremes_remain_inside_the_exact_fp32_partial_sum_bounds() {
    for (x, w) in [(0x48, 0x30), (0xc8, 0xb0)] {
        let input = vec![x; 256];
        let weights = vec![w; 512];
        let c = backward::compile(&input, &weights, &UNIT).unwrap();
        let expected = oracle(&input, &weights, false, false);
        assert_eq!(c.input_gradient, expected.0);
        assert_eq!(c.local_weight_gradient, expected.1);
        assert!(c.integer_dx.iter().all(|s| s.unsigned_abs() <= 1 << 16));
        assert!(c.integer_dw.iter().all(|s| s.unsigned_abs() <= 1 << 18));
    }
}

#[test]
fn malformed_codes_scales_and_shapes_fail_actual_constraints_or_framing() {
    for code in [0x49, 0xc9, 0x7f, 0xff] {
        let mut input = vec![0; 256];
        input[0] = code;
        assert!(matches!(
            backward::compile(&input, &[0; 512], &UNIT),
            Err(backward::Error::Circuit)
        ));
    }
    for code in [0x31, 0xb1, 0x7f, 0xff] {
        let mut weights = vec![0; 512];
        weights[0] = code;
        assert!(matches!(
            backward::compile(&[0; 256], &weights, &UNIT),
            Err(backward::Error::Circuit)
        ));
    }
    for i in 0..3 {
        let mut unit = UNIT;
        unit[i] = 0x3f81;
        assert!(matches!(
            backward::compile(&[0; 256], &[0; 512], &unit),
            Err(backward::Error::Circuit)
        ));
    }
    assert!(matches!(
        backward::compile(&[0; 255], &[0; 512], &UNIT),
        Err(backward::Error::Shape)
    ));
    assert!(matches!(
        backward::compile_claim(&[0; 256], &[0; 512], &UNIT, &[0; 255], &[0; 512], &[0; 512]),
        Err(backward::Error::Shape)
    ));
}

#[test]
fn canonical_program_is_independent_of_private_values_and_all_boundary_words_bind() {
    let (program, groups) = backward::approved().unwrap();
    let (input, weights) = pattern();
    let c = backward::compile(&input, &weights, &UNIT).unwrap();
    assert_eq!(c.circuit.program, program);
    assert_eq!(c.groups, groups);
    let chunks = argument::program_chunks(&program).unwrap();
    println!("BACKWARD_PREFLIGHT wires={} linear={} mul={} byte_queries={} chunks={} trace_variables={:?}",program.wires,program.linear.len(),program.mul.len(),program.byte_queries.len(),chunks.len(),chunks.iter().map(zkml_reduction::adamw_ssa_gkr::trace_variables).collect::<Result<Vec<_>,_>>().unwrap());
    assert!(!program.byte_queries.is_empty());
    for group in 0..6 {
        let mut bad = c.circuit.clone();
        let wire = *c.groups[group].1.last().unwrap();
        bad.witness[wire] += B::one();
        assert!(bad.check().is_err());
    }
    let mut bad = c.circuit.clone();
    bad.witness[program.byte_queries[0]] = B::from(256u64);
    assert!(bad.check().is_err());
}

#[test]
fn six_expected_roots_and_stage_context_are_owned_by_the_approved_statement() {
    let original = statement();
    let roots = backward::expected_roots(&original).unwrap();
    for (i, role) in backward::ROLES.into_iter().enumerate() {
        assert_eq!(
            roots[i].commitment.root,
            layer::root(&original, role).unwrap().commitment.root
        );
    }
    let context = backward::context(&original).unwrap();
    assert_eq!(context.len(), 32);
    let mut changed = original.clone();
    changed.run[0] ^= 1;
    assert_ne!(backward::context(&changed).unwrap(), context);
    changed = original.clone();
    changed.boundaries[layer::Role::NextMasterFp32 as usize]
        .root
        .commitment
        .root = [0xee; 32];
    assert_ne!(backward::context(&changed).unwrap(), context);
    changed = original.clone();
    changed.profile[0] ^= 1;
    assert_eq!(backward::context(&changed), Err(backward::Error::Statement));
    assert!(layer::verify_full_layer(&original).is_err());
}
