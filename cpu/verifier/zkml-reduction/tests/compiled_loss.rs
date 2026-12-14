//! Loss arithmetic/approval checks only. No proof generation in this target.
use ark_ff::One;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    goldilocks::Goldilocks as B,
    hash_pcs::LigeroCommitment,
    private_training::{compiled_layer as layer, compiled_loss as loss},
};

fn oracle(output: &[u16]) -> (u32, Vec<u32>, [f32; 4]) {
    let mut lanes = [0f32; 4];
    let mut trace = Vec::new();
    for group in [0, 4] {
        for column in 0..16 {
            for lane in 0..4 {
                let index = (group + lane) * 16 + column;
                let y = f32::from_bits(u32::from(output[index]) << 16);
                let n = ((index * 11) % 31) as i32 - 15;
                // The bounded grid makes this whole exact multiply-add representable
                // in binary64; exactly one conversion rounds it to FP32.
                lanes[lane] = (f64::from(lanes[lane]) + f64::from(y) * f64::from(n) / 64.0) as f32;
                trace.push(lanes[lane].to_bits());
            }
        }
    }
    let left = lanes[0] + lanes[1];
    trace.push(left.to_bits());
    let right = lanes[2] + lanes[3];
    trace.push(right.to_bits());
    let result = left + right;
    trace.push(result.to_bits());
    (result.to_bits(), trace, lanes)
}
fn pattern() -> Vec<u16> {
    (0..128)
        .map(|index| {
            if index % 17 == 0 {
                return if index % 2 == 0 { 0 } else { 0x8000 };
            }
            let exponent = 109 + (index % 25) as u16;
            let discard = 116u16.saturating_sub(exponent);
            let fraction = if exponent == 133 {
                0
            } else {
                (((index * 37) % 128) as u16 >> discard) << discard
            };
            (((index % 2) as u16) << 15) | (exponent << 7) | fraction
        })
        .collect()
}
fn critical() -> Vec<u16> {
    let mut y = vec![0; 128];
    y[0] = 0x4100;
    y[45] = 0x4100;
    y[24] = 0x3680;
    y[55] = 0x3680;
    y
}
fn statement() -> layer::Statement {
    layer::Statement::new(
        [0x65; 32],
        std::array::from_fn(|i| Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([i as u8 + 1; 32], true),
        }),
    )
    .unwrap()
}

#[test]
fn all131_declared_roundings_match_independent_binary64_fma_oracle() {
    let output = pattern();
    let (expected, trace, _) = oracle(&output);
    let compiled = loss::compile_claim(&output, expected).unwrap();
    compiled.circuit.check().unwrap();
    assert_eq!(compiled.loss, expected);
    assert_eq!(compiled.trace, trace);
    assert_eq!(compiled.trace.len(), 131);
    assert_eq!(
        compiled
            .groups
            .iter()
            .map(|g| g.1.len())
            .collect::<Vec<_>>(),
        vec![128, 1]
    );
    assert!(!compiled.circuit.program.byte_queries.is_empty());
}

#[test]
fn reachable_critical_fixture_requires_the_four_lane_rounding_order() {
    let output = critical();
    let (expected, trace, lanes) = oracle(&output);
    assert_eq!(expected, 0);
    assert_eq!(
        ((lanes[0] + lanes[2]) + (lanes[1] + lanes[3])).to_bits(),
        0x34000000
    );
    let mut sequential = 0f32;
    let mut exact = 0f64;
    for (index, &raw) in output.iter().enumerate() {
        let product = f64::from(f32::from_bits(u32::from(raw) << 16))
            * (((index * 11) % 31) as f64 - 15.0)
            / 64.0;
        sequential = (f64::from(sequential) + product) as f32;
        exact += product;
    }
    assert_eq!(sequential.to_bits(), 0x33800000);
    assert_eq!((exact as f32).to_bits(), 0x34000000);
    let compiled = loss::compile_claim(&output, 0).unwrap();
    assert_eq!(compiled.trace, trace);
    for claim in [0x34000000, 0x33800000] {
        assert!(matches!(
            loss::compile_claim(&output, claim),
            Err(loss::Error::Circuit)
        ));
    }
}

#[test]
fn rounding_inside_an_fma_cannot_be_replaced_by_an_unrounded_grid_sum() {
    let mut output = vec![0; 128];
    output[0] = 0x4100;
    output[14] = 0x4100;
    output[8] = 0x3680;
    let (expected, trace, _) = oracle(&output);
    assert_eq!(expected, 0x35400000); // Twelve units2^-24 after an FMA tie.
    let exact = (11.0f64 * 2.0f64.powi(-24)) as f32;
    assert_eq!(exact.to_bits(), 0x35300000);
    assert_ne!(expected, exact.to_bits());
    let compiled = loss::compile_claim(&output, expected).unwrap();
    assert_eq!(compiled.trace, trace);
    // At column8,lane0 the tiny product is rounded while the large negative
    // accumulator is still present, before column14 cancels that accumulator.
    let exact_fma = -1.875f64 + 11.0f64 * 2.0f64.powi(-24);
    assert_eq!(trace[8 * 4], (exact_fma as f32).to_bits());
    assert_ne!(f64::from(f32::from_bits(trace[8 * 4])), exact_fma);
    assert!(matches!(
        loss::compile_claim(&output, exact.to_bits()),
        Err(loss::Error::Circuit)
    ));
}

#[test]
fn internal_midpoint_ties_and_negative_symmetry_are_checked() {
    let mut even = vec![0; 128];
    even[19] = 0x4100;
    even[24] = 0x3680;
    let c = loss::compile(&even).unwrap();
    assert_eq!(c.loss, 0x3f800000);
    assert_eq!(c.trace, oracle(&even).1);
    let mut odd = vec![0; 128];
    odd[19] = 0x4100;
    odd[24] = 0x3700;
    odd[86] = 0x3680;
    let c = loss::compile(&odd).unwrap();
    assert_eq!(c.loss, 0x3f800002);
    assert_eq!(c.trace, oracle(&odd).1);
    let negative = odd.iter().map(|raw| raw | 0x8000).collect::<Vec<_>>();
    let c = loss::compile(&negative).unwrap();
    assert_eq!(c.loss, 0xbf800002);
    assert_eq!(c.trace, oracle(&negative).1);
    assert!(matches!(
        loss::compile_claim(&odd, 0x3f800001),
        Err(loss::Error::Circuit)
    ));
}

#[test]
fn zeros_negative_zero_and_every_last_position_follow_fixed_seed_semantics() {
    for output in [vec![0; 128], vec![0x8000; 128]] {
        let c = loss::compile(&output).unwrap();
        assert_eq!(c.loss, 0);
        assert_eq!(c.trace, vec![0; 131]);
        assert!(matches!(
            loss::compile_claim(&output, 0x80000000),
            Err(loss::Error::Circuit)
        ));
    }
    let mut last = vec![0; 128];
    last[127] = 0x3f80;
    let c = loss::compile(&last).unwrap();
    assert_eq!(c.trace, oracle(&last).1);
    assert_ne!(c.loss, 0);
    let mut ignored = vec![0; 128];
    for (index, n) in loss::seed_numerators().into_iter().enumerate() {
        if n == 0 {
            ignored[index] = 0xc280;
        }
    }
    let c = loss::compile_claim(&ignored, 0).unwrap();
    assert_eq!(c.trace, vec![0; 131]);
    for (i, n) in loss::seed_numerators().into_iter().enumerate() {
        assert_eq!(
            f32::from_bits(u32::from(layer::fixed_seed_bf16()[i]) << 16),
            f32::from(n) / 64.0
        );
    }
}

#[test]
fn coherent_wrong_loss_sign_exponent_fraction_nan_and_infinity_fail() {
    let output = pattern();
    let expected = oracle(&output).0;
    for claim in [
        expected ^ 1,
        expected ^ (1 << 31),
        0x7f800000,
        0x7fc00000,
        0xff800000,
        0x45000001,
    ] {
        assert!(matches!(
            loss::compile_claim(&output, claim),
            Err(loss::Error::Circuit)
        ));
    }
}

#[test]
fn actual_y_grid_and_finite_bounds_reject_malformed_inputs_even_at_zero_seed() {
    for raw in [
        0x4281, 0xc281, 0x7f80, 0xff80, 0x7fc0, 0xffff, 0x0001, 0x8001, 0x3600, 0x3681,
    ] {
        let mut output = vec![0; 128];
        output[7] = raw; // public coefficient zero.
        assert!(matches!(loss::compile(&output), Err(loss::Error::Circuit)));
    }
    assert!(matches!(loss::compile(&[0; 127]), Err(loss::Error::Shape)));
    for raw in [0x4280, 0xc280, 0x3680, 0xb680] {
        let mut output = vec![0; 128];
        output[127] = raw;
        let c = loss::compile(&output).unwrap();
        assert_eq!(c.trace, oracle(&output).1);
    }
}

#[test]
fn canonical_program_is_independent_of_private_values_and_rounding_branches() {
    let (program, groups) = loss::approved().unwrap();
    for output in [pattern(), critical(), vec![0x8000; 128]] {
        let c = loss::compile(&output).unwrap();
        assert_eq!(c.circuit.program, program);
        assert_eq!(c.groups, groups);
    }
    assert_eq!(
        groups.iter().map(|g| g.0.as_str()).collect::<Vec<_>>(),
        loss::ROLES.map(|r| layer::role_spec(r).name)
    );
}

#[test]
fn boundary_and_byte_witness_tampering_is_rejected() {
    let c = loss::compile(&pattern()).unwrap();
    for group in 0..2 {
        let mut bad = c.circuit.clone();
        bad.witness[c.groups[group].1[0]] += B::one();
        assert!(bad.check().is_err());
    }
    let mut bad = c.circuit.clone();
    bad.witness[c.circuit.program.byte_queries[0]] = B::from(256u64);
    assert!(bad.check().is_err());
}

#[test]
fn scalar_integer_rounding_hint_agrees_with_independent_fp32_conversion() {
    for magnitude in [
        1i64,
        2,
        3,
        (1 << 23) - 1,
        1 << 23,
        (1 << 24) + 1,
        (1 << 24) + 3,
        (1 << 25) - 1,
        (1 << 35) - 1,
        1 << 35,
    ] {
        for sum in [magnitude, -magnitude] {
            let (raw, q) = loss::round_hint(sum);
            let native = ((sum as f64) * 2.0f64.powi(-24)) as f32;
            assert_eq!(raw, native.to_bits());
            assert_eq!(q as f64, f64::from(native) * 2.0f64.powi(24));
        }
    }
}

#[test]
fn verifier_owns_both_roots_and_binds_the_entire_layer_context() {
    let original = statement();
    let roots = loss::expected_roots(&original).unwrap();
    for (index, role) in loss::ROLES.into_iter().enumerate() {
        assert_eq!(
            roots[index].commitment.root,
            layer::root(&original, role).unwrap().commitment.root
        );
    }
    let context = loss::context(&original).unwrap();
    assert_eq!(context.len(), 32);
    let mut changed = original.clone();
    changed.run[0] ^= 1;
    assert_ne!(loss::context(&changed).unwrap(), context);
    changed = original.clone();
    changed.boundaries[layer::Role::NextMasterFp32 as usize]
        .root
        .commitment
        .root = [0xee; 32];
    assert_ne!(loss::context(&changed).unwrap(), context);
    changed = original.clone();
    changed.profile[0] ^= 1;
    assert_eq!(loss::context(&changed), Err(loss::Error::Statement));
    assert!(layer::verify_full_layer(&original).is_err());
}
