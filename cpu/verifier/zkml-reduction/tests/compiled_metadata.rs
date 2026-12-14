//! Targeted metadata constraint/approval checks on public development data.
//! These are not cryptographic proofs or a native-binary refinement theorem.
use ark_ff::One;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    goldilocks::Goldilocks as B,
    hash_pcs::LigeroCommitment,
    private_training::{
        argument, compiled_layer as layer, compiled_metadata as metadata, step_layout,
    },
};

#[derive(Clone)]
struct Fixture {
    input: Vec<u16>,
    weights: Vec<u32>,
    scales: Vec<u16>,
    histories: Vec<u16>,
    next_scales: Vec<u32>,
    next_histories: Vec<u32>,
}
fn native_amax(values: impl IntoIterator<Item = u16>) -> u16 {
    let maximum = values
        .into_iter()
        .map(|raw| f32::from_bits(u32::from(raw) << 16).abs())
        .fold(0f32, f32::max);
    let raw = (maximum.to_bits() >> 16) as u16;
    if raw < 0x0080 { 0 } else { raw }
}
impl Fixture {
    fn zero() -> Self {
        let mut fixture = Self {
            input: vec![0; metadata::INPUT_WORDS],
            weights: vec![0; metadata::WEIGHT_WORDS],
            scales: vec![metadata::UNIT_BF16; metadata::SCALE_WORDS],
            histories: vec![0; metadata::HISTORY_WORDS],
            next_scales: vec![metadata::UNIT_FP32; metadata::SCALE_WORDS],
            next_histories: vec![0; metadata::HISTORY_WORDS],
        };
        fixture.refresh();
        fixture
    }
    fn varied() -> Self {
        let mut fixture = Self::zero();
        for (i, word) in fixture.input.iter_mut().enumerate() {
            *word = [0, 0x8000, 1, 0x807f, 0x0080, 0x3f80, 0xbfa0][i % 7];
        }
        for (i, word) in fixture.weights.iter_mut().enumerate() {
            *word = u32::from([0u16, 0x8000, 1, 0x807f, 0x0080, 0x3e80, 0xbea0][i % 7]) << 16;
        }
        fixture.input[metadata::INPUT_WORDS - 1] = 0xc080;
        fixture.weights[metadata::WEIGHT_WORDS - 1] = 0xbf00_0000;
        fixture.refresh();
        fixture
    }
    fn refresh(&mut self) {
        self.next_histories.fill(0);
        let maxima = [
            native_amax(self.input.iter().copied()),
            native_amax(self.weights.iter().map(|&raw| (raw >> 16) as u16)),
            native_amax(layer::fixed_seed_bf16()),
        ];
        for (class, raw) in maxima.into_iter().enumerate() {
            self.next_histories[class * layer::HISTORY] = u32::from(raw) << 16;
        }
    }
    fn witness(&self) -> metadata::Witness<'_> {
        metadata::Witness {
            input: &self.input,
            weights_bf16_expanded: &self.weights,
            compute_scales: &self.scales,
            compute_histories: &self.histories,
            overwrite_scales: &self.next_scales,
            overwrite_histories: &self.next_histories,
        }
    }
    fn words(&self, group: usize) -> Vec<u32> {
        match group {
            0 => self.input.iter().map(|&word| u32::from(word)).collect(),
            1 => self.weights.clone(),
            2 => self.scales.iter().map(|&word| u32::from(word)).collect(),
            3 => self.histories.iter().map(|&word| u32::from(word)).collect(),
            4 => self.next_scales.clone(),
            5 => self.next_histories.clone(),
            _ => unreachable!(),
        }
    }
}
fn statement() -> layer::Statement {
    let roots = std::array::from_fn(|index| Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([index as u8 + 1; 32], true),
    });
    layer::Statement::new([0x4d; 32], roots).unwrap()
}

#[test]
fn six_typed_ports_and_all_metadata_words_match_the_fresh_native_rule() {
    let fixture = Fixture::varied();
    let compiled = metadata::compile(&fixture.witness()).unwrap();
    assert_eq!(compiled.amax_bf16, [0x4080, 0x3f00, 0x3e70]);
    assert_eq!(compiled.groups.len(), 6);
    for (index, ((name, wires), role)) in compiled.groups.iter().zip(metadata::ROLES).enumerate() {
        assert_eq!(name, layer::role_spec(role).name);
        assert_eq!(wires.len(), layer::role_spec(role).words);
        for (&wire, raw) in wires.iter().zip(fixture.words(index)) {
            assert_eq!(compiled.circuit.witness[wire], B::from(raw));
        }
    }
    compiled.circuit.check().unwrap();
}

#[test]
fn zero_signs_subnormal_maxima_and_minimum_normals_follow_exact_ftz_boundary() {
    for raw in [
        0, 0x8000, 1, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x0081, 0x8081,
    ] {
        let mut fixture = Fixture::zero();
        fixture.input.fill(raw);
        fixture.weights.fill(u32::from(raw) << 16);
        fixture.refresh();
        let compiled = metadata::compile(&fixture.witness()).unwrap();
        let expected = native_amax([raw]);
        assert_eq!(compiled.amax_bf16, [expected, expected, 0x3e70]);
        assert_eq!(fixture.next_histories[0], u32::from(expected) << 16);
        assert_eq!(
            fixture.next_histories[layer::HISTORY],
            u32::from(expected) << 16
        );
        assert_eq!(fixture.next_histories[2 * layer::HISTORY], 0x3e70_0000);
    }
}

#[test]
fn last_coordinates_tied_maxima_and_both_signs_are_part_of_the_maximum() {
    for index in [0, metadata::INPUT_WORDS / 2, metadata::INPUT_WORDS - 1] {
        let mut fixture = Fixture::zero();
        fixture.input[index] = 0xc020; // -2.5, larger absolute value than +1.
        fixture.input[(index + 1) % metadata::INPUT_WORDS] = 0x3f80;
        fixture.weights[metadata::WEIGHT_WORDS - 1] = 0xbec0_0000;
        fixture.weights[metadata::WEIGHT_WORDS / 2] = 0x3ec0_0000; // Exact tie.
        fixture.refresh();
        let compiled = metadata::compile(&fixture.witness()).unwrap();
        assert_eq!(compiled.amax_bf16, [0x4020, 0x3ec0, 0x3e70]);
    }
}

#[test]
fn history_heads_use_pre_fp8_bf16_values_and_original_public_seed() {
    let mut fixture = Fixture::zero();
    fixture.input[255] = 0x402f;
    fixture.weights[511] = 0x3e8f_0000;
    fixture.refresh();
    metadata::compile(&fixture.witness()).unwrap();
    for (class, wrong_fp8_amax) in [0x4030_0000, 0x3e90_0000, 0x3e80_0000]
        .into_iter()
        .enumerate()
    {
        let mut wrong = fixture.clone();
        wrong.next_histories[class * layer::HISTORY] = wrong_fp8_amax;
        assert_eq!(
            metadata::compile(&wrong.witness()).err(),
            Some(metadata::Error::Circuit)
        );
    }
    // Staged BF16 min-normal must survive even if the original FP32 master
    // was a subnormal which rounded upward during the earlier conversion.
    fixture.weights.fill(0x0080_0000);
    fixture.refresh();
    assert_eq!(
        metadata::compile(&fixture.witness()).unwrap().amax_bf16[1],
        0x0080
    );
}

#[test]
fn coherent_wrong_nonmaximum_heads_and_nonzero_tails_fail_actual_constraints() {
    let fixture = Fixture::varied();
    for class in 0..3 {
        let correct = fixture.next_histories[class * layer::HISTORY];
        for wrong in [
            0,
            0x8000_0000,
            correct ^ 1,
            correct - 0x10000,
            correct + 0x10000,
            0x7f80_0000,
            0x7fc0_0000,
        ] {
            let mut changed = fixture.clone();
            changed.next_histories[class * layer::HISTORY] = wrong;
            assert_eq!(
                metadata::compile(&changed.witness()).err(),
                Some(metadata::Error::Circuit)
            );
        }
        for offset in [1, layer::HISTORY - 1] {
            for wrong in [1, 0x8000_0000, 0x3f80_0000] {
                let mut changed = fixture.clone();
                changed.next_histories[class * layer::HISTORY + offset] = wrong;
                assert_eq!(
                    metadata::compile(&changed.witness()).err(),
                    Some(metadata::Error::Circuit)
                );
            }
        }
    }
}

#[test]
fn old_state_and_all_three_new_scales_are_constrained_to_fresh_constants() {
    let fixture = Fixture::varied();
    for class in 0..3 {
        for wrong in [0, 0x3f81, 0xbf80] {
            let mut changed = fixture.clone();
            changed.scales[class] = wrong;
            assert_eq!(
                metadata::compile(&changed.witness()).err(),
                Some(metadata::Error::Circuit)
            );
        }
        for wrong in [0, 0x3f80_0001, 0x3f00_0000, 0xbf80_0000] {
            let mut changed = fixture.clone();
            changed.next_scales[class] = wrong;
            assert_eq!(
                metadata::compile(&changed.witness()).err(),
                Some(metadata::Error::Circuit)
            );
        }
        for offset in [0, layer::HISTORY - 1] {
            for wrong in [1, 0x8000, 0x3f80] {
                let mut changed = fixture.clone();
                changed.histories[class * layer::HISTORY + offset] = wrong;
                assert_eq!(
                    metadata::compile(&changed.witness()).err(),
                    Some(metadata::Error::Circuit)
                );
            }
        }
    }
}

#[test]
fn finite_domains_and_exact_bf16_expansion_are_circuit_constraints() {
    for raw in [0x4081, 0x7f80, 0x7fc0, 0xc081, 0xff80, 0xffc0] {
        let mut fixture = Fixture::zero();
        fixture.input[metadata::INPUT_WORDS - 1] = raw;
        assert_eq!(
            metadata::compile(&fixture.witness()).err(),
            Some(metadata::Error::Circuit)
        );
    }
    for raw in [
        1,
        0x8000_0001,
        0x3e80_0001,
        0x3f01_0000,
        0xbf01_0000,
        0x7f80_0000,
        0xffc0_0000,
    ] {
        let mut fixture = Fixture::zero();
        fixture.weights[metadata::WEIGHT_WORDS - 1] = raw;
        assert_eq!(
            metadata::compile(&fixture.witness()).err(),
            Some(metadata::Error::Circuit)
        );
    }
}

#[test]
fn valid_private_values_have_one_approved_program_and_all_ports_bind() {
    let fixture = Fixture::varied();
    let compiled = metadata::compile(&fixture.witness()).unwrap();
    let (program, groups) = metadata::approved().unwrap();
    assert_eq!(compiled.circuit.program, program);
    assert_eq!(compiled.groups, groups);
    for (_, wires) in &compiled.groups {
        for index in [0, wires.len() / 2, wires.len() - 1] {
            let mut changed = compiled.circuit.witness.clone();
            changed[wires[index]] += B::one();
            assert!(program.check(&changed).is_err());
        }
    }
    for &wire in program.byte_queries.iter().take(4) {
        let mut changed = compiled.circuit.witness.clone();
        changed[wire] = B::from(256u32);
        assert!(program.check(&changed).is_err());
    }
    let chunks = argument::program_chunks(&program).unwrap();
    assert_eq!(chunks.len(), 1);
    let approved = argument::approved_groups(&program, &groups).unwrap();
    let layout = step_layout::plan(program.wires, &approved).unwrap();
    assert!(step_layout::port_openings(&layout).unwrap() <= pcs::MAX_NATIVE_OPENINGS);
}

#[test]
fn all_six_lengths_are_framing_rules_not_prover_selected_shapes() {
    for group in 0..6 {
        let mut fixture = Fixture::zero();
        match group {
            0 => {
                fixture.input.pop();
            }
            1 => {
                fixture.weights.pop();
            }
            2 => {
                fixture.scales.pop();
            }
            3 => {
                fixture.histories.pop();
            }
            4 => {
                fixture.next_scales.pop();
            }
            5 => {
                fixture.next_histories.pop();
            }
            _ => unreachable!(),
        }
        assert_eq!(
            metadata::compile(&fixture.witness()).err(),
            Some(metadata::Error::Shape)
        );
    }
}

#[test]
fn verifier_owns_the_six_roots_seed_and_complete_stage_context() {
    let original = statement();
    let context = metadata::context(&original).unwrap();
    let roots = metadata::expected_roots(&original).unwrap();
    for (root, role) in roots.iter().zip(metadata::ROLES) {
        assert_eq!(
            root.commitment.root,
            original.boundaries[role as usize].root.commitment.root
        );
    }
    assert_eq!(native_amax(layer::fixed_seed_bf16()), 0x3e70);
    assert_ne!(
        context,
        layer::stage_context(&original, layer::Stage::QuantizationStateOverwrite).unwrap()
    );
    let mut changed = original.clone();
    changed.run[0] ^= 1;
    assert_ne!(metadata::context(&changed).unwrap(), context);
    let mut changed = original.clone();
    changed.boundaries[layer::Role::NextMasterFp32 as usize]
        .root
        .commitment
        .root[0] ^= 0x80;
    assert_ne!(metadata::context(&changed).unwrap(), context);
    let mut changed = original;
    changed.profile[0] ^= 1;
    assert_eq!(metadata::context(&changed), Err(metadata::Error::Statement));
}
