//! Constraint/host-oracle tests of the norm subcomponent. No proof jobs and no
//! claim that standalone host arithmetic refines the installed compiled binary.
use ark_ff::One;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    goldilocks::Goldilocks as B,
    hash_pcs::LigeroCommitment,
    private_training::{argument, compiled_layer as layer, compiled_norm as norm, step_layout},
};

fn native_norm(gradient: &[u32]) -> (u32, u32, Vec<u32>) {
    let mut lanes = [0f32; 4];
    let mut trace = Vec::new();
    for base in [0, 4, 8, 12] {
        for column in 0..32 {
            for lane in 0..4 {
                let g = f32::from_bits(gradient[(base + lane) * 32 + column]);
                lanes[lane] = g.mul_add(g, lanes[lane]);
                trace.push(lanes[lane].to_bits());
            }
        }
    }
    let left = lanes[0] + lanes[1];
    trace.push(left.to_bits());
    let right = lanes[2] + lanes[3];
    trace.push(right.to_bits());
    let sum = left + right;
    trace.push(sum.to_bits());
    (sum.to_bits(), sum.sqrt().to_bits(), trace)
}

fn fixture() -> Vec<u32> {
    let values = [
        0,
        0x8000_0000,
        0x3800_0000,
        0xb800_0000,
        0x3dcd_0000,
        0xbdcd_0000,
        0x3f80_0000,
        0x4100_0000,
    ];
    (0..norm::WORDS).map(|i| values[i % values.len()]).collect()
}
fn statement() -> layer::Statement {
    let roots = std::array::from_fn(|i| Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([i as u8 + 1; 32], true),
    });
    layer::Statement::new([0x71; 32], roots).unwrap()
}

#[test]
fn norm_matches_ordered_fp32_fmas_all515_roundings_and_sqrt() {
    for gradient in [
        fixture(),
        vec![8f32.to_bits(); norm::WORDS],
        vec![0x3800_0000; norm::WORDS],
    ] {
        let expected = native_norm(&gradient);
        let actual = norm::compile(&gradient).unwrap();
        actual.circuit.check().unwrap();
        assert_eq!(actual.sum_square, expected.0);
        assert_eq!(actual.norm, expected.1);
        assert_eq!(actual.trace, expected.2);
        assert_eq!(actual.trace.len(), 515);
        assert_eq!(actual.groups.len(), 2);
        assert_eq!(actual.groups[0].1.len(), 512);
        assert_eq!(actual.groups[1].1.len(), 1);
    }
    let maximum = norm::compile(&vec![8f32.to_bits(); norm::WORDS]).unwrap();
    assert_eq!(maximum.sum_square, 32768f32.to_bits());
    assert_eq!(maximum.norm, 0x4335_04f3);
    assert_eq!(
        &maximum.trace[512..],
        &[16384f32.to_bits(), 16384f32.to_bits(), 32768f32.to_bits()]
    );
}

#[test]
fn source_grid_signs_and_zero_keep_one_approved_program() {
    let (program, groups) = norm::approved().unwrap();
    for gradient in [fixture(), vec![0x8000_0000; 512], vec![8f32.to_bits(); 512]] {
        let compiled = norm::compile(&gradient).unwrap();
        assert_eq!(compiled.circuit.program, program);
        assert_eq!(compiled.groups, groups);
    }
    let zero = norm::compile(&[0x8000_0000; 512]).unwrap();
    assert_eq!(zero.sum_square, 0);
    assert_eq!(zero.norm, 0);
    assert!(norm::compile_claim(&[0; 512], 0x8000_0000).is_err());
}

#[test]
fn unrounded_square_sum_is_not_an_approved_replacement() {
    let mut gradient = vec![0; 512];
    // Only lane0 is active. After its initial1, each of127 tiny squares is
    // separately rounded away; retaining an exact field sum changes the norm.
    for row in [0, 4, 8, 12] {
        for column in 0..32 {
            gradient[row * 32 + column] = 0x3880_0000;
        }
    }
    gradient[0] = 1f32.to_bits();
    let actual = norm::compile(&gradient).unwrap();
    assert_eq!(actual.sum_square, 1f32.to_bits());
    assert_eq!(actual.norm, 1f32.to_bits());
    let wrong_sum = (1.0f64 + 127.0 * 2f64.powi(-28)) as f32;
    let wrong_norm = wrong_sum.sqrt().to_bits();
    assert_ne!(wrong_norm, actual.norm);
    assert!(norm::compile_claim(&gradient, wrong_norm).is_err());
    assert!(norm::compile_sum_claim(&gradient, wrong_sum.to_bits(), wrong_norm).is_err());
}

#[test]
fn source_shape_grid_bounds_and_nonfinite_values_fail_closed() {
    assert!(matches!(norm::compile(&[0; 511]), Err(norm::Error::Shape)));
    assert!(matches!(norm::compile(&[0; 513]), Err(norm::Error::Shape)));
    for raw in [
        0x3f80_0001,
        0x3780_0000,
        0x3801_0000,
        0x4101_0000,
        0x7f80_0000,
        0x7fc0_0000,
    ] {
        for sign in [0, 0x8000_0000] {
            let mut gradient = vec![0; 512];
            gradient[511] = raw | sign;
            assert_eq!(norm::compile(&gradient).err(), Some(norm::Error::Circuit));
        }
    }
}

#[test]
fn changed_gradient_norm_and_byte_witnesses_are_rejected() {
    let actual = norm::compile(&fixture()).unwrap();
    for wire in [
        actual.groups[0].1[0],
        actual.groups[0].1[511],
        actual.groups[1].1[0],
        actual.circuit.program.byte_queries[0],
    ] {
        let mut values = actual.circuit.witness.clone();
        values[wire] += B::one();
        assert!(actual.circuit.program.check(&values).is_err());
    }
    assert!(norm::compile_claim(&fixture(), actual.norm ^ 1).is_err());
    assert!(norm::compile_claim(&fixture(), actual.norm | 0x8000_0000).is_err());
    assert!(norm::compile_claim(&fixture(), 0x7fc0_0000).is_err());
    let approved_groups =
        argument::approved_groups(&actual.circuit.program, &actual.groups).unwrap();
    let ports = step_layout::plan(actual.circuit.program.wires, &approved_groups).unwrap();
    assert!(step_layout::port_openings(&ports).unwrap() <= pcs::MAX_NATIVE_OPENINGS);
}

#[test]
fn expected_root_order_and_context_bind_the_complete_optimizer_envelope() {
    let st = statement();
    let roots = norm::expected_roots(&st).unwrap();
    assert_eq!(
        roots[0].commitment.root,
        st.boundaries[layer::Role::WeightGradientFp32 as usize]
            .root
            .commitment
            .root
    );
    assert_eq!(
        roots[1].commitment.root,
        st.boundaries[layer::Role::GradientNormFp32 as usize]
            .root
            .commitment
            .root
    );
    let context = norm::context(&st).unwrap();
    assert_eq!(context.len(), 32);
    let mut changed = st.clone();
    changed.run[0] ^= 1;
    assert_ne!(norm::context(&changed).unwrap(), context);
    let mut changed = st;
    changed.profile[0] ^= 1;
    assert_eq!(norm::context(&changed), Err(norm::Error::Statement));
}

#[test]
#[ignore = "requires explicit public saved-oracle JSON via COMPILED_NORM_ORACLE_FIXTURES; no proof job"]
fn norm_matches_saved_public_optimizer_oracle_fixtures() {
    let path = std::env::var_os("COMPILED_NORM_ORACLE_FIXTURES")
        .expect("explicit saved public-oracle fixture JSON");
    let rows: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let rows = rows.as_object().unwrap();
    assert!(!rows.is_empty());
    for (name, row) in rows {
        let words = &row["words"];
        let gradient = words["gradient"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        let actual = norm::compile(&gradient).unwrap();
        assert_eq!(
            actual.norm as u64,
            words["norm"][0].as_u64().unwrap(),
            "norm {name}"
        );
        assert_eq!(
            actual.sum_square as u64,
            words["sum_square"][0].as_u64().unwrap(),
            "sum-square {name}"
        );
    }
}
