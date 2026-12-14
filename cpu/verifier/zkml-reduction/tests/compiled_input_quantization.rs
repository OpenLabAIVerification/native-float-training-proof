//! Fixed-input-stage arithmetic tests; no proof jobs or whole-layer acceptance.
use ark_ff::{One, Zero};
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    goldilocks::Goldilocks as B,
    hash_pcs::LigeroCommitment,
    private_training::{compiled_input as input, compiled_layer as layer},
};

fn fixture() -> Vec<u16> {
    let corners = [
        0, 0x8000, 1, 0x8001, 0x3f80, 0xbf80, 0x3f88, 0x3f89, 0x4080, 0xc080, 0x3a80, 0xba80,
        0x3a81, 0x3f98, 0xbf98, 0x3f99,
    ];
    (0..input::INPUT_WORDS)
        .map(|i| corners[i % corners.len()])
        .collect()
}
fn scales() -> [u16; 3] {
    [input::UNIT_SCALE_BF16; 3]
}
fn statement() -> layer::Statement {
    let roots = std::array::from_fn(|index| Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([index as u8 + 1; 32], true),
    });
    layer::Statement::new([0x73; 32], roots).unwrap()
}

fn independent_nearest(raw: u16) -> u8 {
    let value = f64::from(f32::from_bits(((raw & 0x7fff) as u32) << 16));
    let mut best = 0u8;
    let mut distance = f64::INFINITY;
    for code in 0u8..127 {
        let exponent = code >> 3;
        let fraction = code & 7;
        let units = if exponent == 0 {
            u32::from(fraction)
        } else {
            (8 + u32::from(fraction)) << (exponent - 1)
        };
        let candidate = (f64::from(units) / 512.0 - value).abs();
        if candidate < distance || (candidate == distance && code & 1 == 0 && best & 1 != 0) {
            distance = candidate;
            best = code;
        }
    }
    best | ((raw >> 8) as u8 & 0x80)
}

#[test]
fn bf16_corners_match_independent_standard_e4m3_rne_including_signed_zero() {
    let values = fixture();
    let compiled = input::compile(&values, &scales()).unwrap();
    compiled.circuit.check().unwrap();
    assert_eq!(
        compiled.codes,
        values
            .iter()
            .map(|&raw| independent_nearest(raw))
            .collect::<Vec<_>>()
    );
    assert_eq!(&compiled.codes[..4], &[0, 0x80, 0, 0x80]);
    assert_eq!(compiled.codes[6], 0x38); // 1.0625 ties to 1.0.
    assert_eq!(compiled.codes[7], 0x39); // Next BF16 word rounds to 1.125.
    assert_eq!(compiled.codes[8], 0x48); // Positive four is in domain.
    assert_eq!(compiled.codes[9], 0xc8);
    assert_eq!(compiled.codes[10], 0); // Half of smallest FP8 subnormal.
    assert_eq!(compiled.codes[11], 0x80);
    assert_eq!(compiled.codes[12], 1);
    assert!(!compiled.circuit.program.byte_queries.is_empty());
}

#[test]
fn raw16_inputs_are_provably_expanded_and_all_three_scale_words_are_bound() {
    let values = fixture();
    let compiled = input::compile(&values, &scales()).unwrap();
    assert_eq!(compiled.groups.len(), 3);
    assert_eq!(
        compiled
            .groups
            .iter()
            .map(|g| g.1.len())
            .collect::<Vec<_>>(),
        vec![256, 3, 256]
    );
    for (index, &wire) in compiled.groups[0].1.iter().enumerate() {
        assert_eq!(
            compiled.circuit.witness[wire],
            B::from(values[index] as u64)
        );
    }
    let raw_wire = compiled.groups[0].1[6];
    let expansion = compiled
        .circuit
        .program
        .linear
        .iter()
        .find(|gate| gate.left == raw_wire && gate.ca == B::from(1u64 << 16) && gate.cb.is_zero())
        .expect("explicit raw16<<16 arithmetic gate")
        .out;
    assert_eq!(
        compiled.circuit.witness[expansion],
        B::from((values[6] as u64) << 16)
    );
    let mut bad = compiled.circuit.clone();
    bad.witness[expansion] += B::one();
    assert!(bad.check().is_err());
    for &wire in &compiled.groups[1].1 {
        let mut bad = compiled.circuit.clone();
        bad.witness[wire] += B::one();
        assert!(bad.check().is_err());
    }
}

#[test]
fn input_output_bit_and_byte_witness_changes_are_rejected() {
    let compiled = input::compile(&fixture(), &scales()).unwrap();
    for group in [0, 2] {
        let mut bad = compiled.circuit.clone();
        bad.witness[compiled.groups[group].1[0]] += B::one();
        assert!(bad.check().is_err());
    }
    let boolean = compiled
        .circuit
        .program
        .mul
        .iter()
        .find(|gate| gate.left == gate.right && gate.left == gate.out)
        .unwrap()
        .out;
    let mut bad = compiled.circuit.clone();
    bad.witness[boolean] = B::from(2u64);
    assert!(bad.check().is_err());
    let mut bad = compiled.circuit.clone();
    bad.witness[compiled.circuit.program.byte_queries[0]] = B::from(256u64);
    assert!(bad.check().is_err());
}

#[test]
fn domain_and_unit_scale_constraints_reject_bounds_nonfinite_and_other_scales() {
    for raw in [0x4081, 0xc081, 0x7f80, 0xff80, 0x7fc0, 0xffc0] {
        let mut values = vec![0; input::INPUT_WORDS];
        values[0] = raw;
        assert!(matches!(
            input::compile(&values, &scales()),
            Err(input::Error::Circuit)
        ));
    }
    for index in 0..3 {
        for raw in [0, 0x8000, 0x3f81, 0xbf80, 0x7f80] {
            let mut changed = scales();
            changed[index] = raw;
            assert!(matches!(
                input::compile(&vec![0; input::INPUT_WORDS], &changed),
                Err(input::Error::Circuit)
            ));
        }
    }
    assert!(matches!(
        input::compile(&[0; 255], &scales()),
        Err(input::Error::Shape)
    ));
    assert!(matches!(
        input::compile(&[0; 256], &[0x3f80; 2]),
        Err(input::Error::Shape)
    ));
}

#[test]
fn canonical_program_and_ports_do_not_depend_on_private_values() {
    let (program, groups) = input::approved().unwrap();
    let compiled = input::compile(&fixture(), &scales()).unwrap();
    assert_eq!(compiled.circuit.program, program);
    assert_eq!(compiled.groups, groups);
    let negative_zero = input::compile(&[0x8000; 256], &scales()).unwrap();
    assert_eq!(negative_zero.circuit.program, program);
    assert_eq!(negative_zero.groups, groups);
    assert_eq!(negative_zero.codes, vec![0x80; 256]);
    assert_eq!(program.digest(), compiled.circuit.program.digest());
    assert_eq!(
        groups.iter().map(|g| g.0.as_str()).collect::<Vec<_>>(),
        input::ROLES.map(|role| layer::role_spec(role).name)
    );
}

#[test]
fn expected_roots_and_context_follow_complete_layer_approval_not_prover_maps() {
    let original = statement();
    let roots = input::expected_roots(&original).unwrap();
    for (index, role) in input::ROLES.into_iter().enumerate() {
        assert_eq!(
            roots[index].commitment.root,
            layer::root(&original, role).unwrap().commitment.root
        );
    }
    let context = input::context(&original).unwrap();
    assert_eq!(context.len(), 32);
    // Even a non-input-stage root changes the enclosing whole-layer claim.
    let mut changed = original.clone();
    changed.boundaries[layer::Role::NextMasterFp32 as usize]
        .root
        .commitment
        .root = [0xee; 32];
    assert_ne!(input::context(&changed).unwrap(), context);
    changed = original.clone();
    changed.run[0] ^= 1;
    assert_ne!(input::context(&changed).unwrap(), context);
    changed = original.clone();
    changed.profile[0] ^= 1;
    assert_eq!(input::context(&changed), Err(input::Error::Statement));
    changed = original.clone();
    changed.boundaries.swap(0, 1);
    assert!(input::expected_roots(&changed).is_err());
}

#[test]
fn fixed_seed_is_public_constant_and_no_stage_port_accepts_private_dy() {
    assert_eq!(
        input::ROLES,
        [
            layer::Role::InputBf16,
            layer::Role::ComputeScalesBf16,
            layer::Role::InputE4m3fn
        ]
    );
    assert_eq!(layer::fixed_seed_bf16()[0], 0xbe70);
    assert_eq!(layer::fixed_seed_e5m2()[0], 0xb4);
    assert!(matches!(
        layer::verify_full_layer(&statement()),
        Err(layer::Error::ProofBundleRequired)
    ));
}
