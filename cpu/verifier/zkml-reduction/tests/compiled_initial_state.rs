//! Fast constraint/approval tests, not accepted cryptographic proofs. Synthetic
//! Merkle roots below test context binding and framing only. All fixture values
//! used by these tests are explicitly public development data.

use ark_ff::{One, Zero};
use std::collections::HashMap;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    goldilocks::Goldilocks as B,
    hash_pcs::LigeroCommitment,
    private_training::{
        argument, compiled_initial as initial, compiled_layer as layer, step_layout,
    },
};

#[derive(Clone)]
struct Fixture {
    masters: Vec<u32>,
    input: Vec<u16>,
    m: Vec<u32>,
    v: Vec<u32>,
    count: u32,
    scales: Vec<u32>,
    histories: Vec<u32>,
    compute_scales: Vec<u16>,
    compute_histories: Vec<u16>,
}
impl Fixture {
    fn valid() -> Self {
        let masters = [
            0,
            0x8000_0000,
            1,
            0x8000_0001,
            0x007f_ffff,
            0x807f_ffff,
            0x3f00_0000,
            0xbf00_0000,
        ];
        let input = [0, 0x8000, 1, 0x8001, 0x007f, 0x807f, 0x4080, 0xc080];
        Self {
            masters: (0..layer::N * layer::K)
                .map(|i| masters[i % masters.len()])
                .collect(),
            input: (0..layer::M * layer::K)
                .map(|i| input[i % input.len()])
                .collect(),
            m: vec![0; layer::N * layer::K],
            v: vec![0; layer::N * layer::K],
            count: 0,
            scales: vec![0x3f80_0000; 3],
            histories: vec![0; 3 * layer::HISTORY],
            compute_scales: vec![0x3f80; 3],
            compute_histories: vec![0; 3 * layer::HISTORY],
        }
    }
    fn witness(&self) -> initial::Witness<'_> {
        initial::Witness {
            masters: &self.masters,
            input: &self.input,
            m: &self.m,
            v: &self.v,
            count: self.count,
            scales: &self.scales,
            histories: &self.histories,
            compute_scales: &self.compute_scales,
            compute_histories: &self.compute_histories,
        }
    }
    fn words(&self, index: usize) -> Vec<u32> {
        match index {
            0 => self.masters.clone(),
            1 => self.input.iter().map(|&word| word as u32).collect(),
            2 => self.m.clone(),
            3 => self.v.clone(),
            4 => vec![self.count],
            5 => self.scales.clone(),
            6 => self.histories.clone(),
            7 => self
                .compute_scales
                .iter()
                .map(|&word| word as u32)
                .collect(),
            8 => self
                .compute_histories
                .iter()
                .map(|&word| word as u32)
                .collect(),
            _ => unreachable!(),
        }
    }
}

fn statement() -> layer::Statement {
    let roots = std::array::from_fn(|index| Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([index as u8 + 1; 32], true),
    });
    layer::Statement::new([0x41; 32], roots).unwrap()
}

#[test]
fn valid_tiny_signed_values_and_constant_state_match_the_approved_program() {
    let fixture = Fixture::valid();
    let compiled = initial::compile(&fixture.witness()).unwrap();
    compiled.circuit.check().unwrap();
    let (program, groups) = initial::approved().unwrap();
    assert_eq!(compiled.circuit.program, program);
    assert_eq!(compiled.groups, groups);
    assert_eq!(groups.len(), 9);
    for (index, ((name, wires), role)) in groups.iter().zip(initial::ROLES).enumerate() {
        let spec = layer::role_spec(role);
        assert_eq!(name, spec.name);
        assert_eq!(wires.len(), spec.words);
        let expected = fixture.words(index);
        for (coordinate, &wire) in wires.iter().enumerate() {
            assert_eq!(
                compiled.circuit.witness[wire],
                B::from(expected[coordinate])
            );
        }
    }
    // Direct constant encodings establish precisely these fresh metadata casts.
    for index in 0..3 {
        assert_eq!(
            (fixture.scales[index] >> 16) as u16,
            fixture.compute_scales[index]
        );
    }
    for index in 0..3 * layer::HISTORY {
        assert_eq!(
            (fixture.histories[index] >> 16) as u16,
            fixture.compute_histories[index]
        );
    }
}

#[test]
fn canonical_boundary_words_are_checked_at_every_coordinate() {
    let compiled = initial::compile(&Fixture::valid().witness()).unwrap();
    let circuit = &compiled.circuit;
    let mut by_wire: HashMap<usize, Vec<usize>> = HashMap::new();
    for (index, gate) in circuit.program.linear.iter().enumerate() {
        for wire in [gate.left, gate.right, gate.out] {
            by_wire.entry(wire).or_default().push(index);
        }
    }
    // Check a violated actual gate for EVERY boundary coordinate. This avoids
    // cloning/rechecking the entire large program thousands of times; a failed
    // individual equation necessarily makes Program::check reject that witness.
    for (name, wires) in &compiled.groups {
        for (coordinate, &wire) in wires.iter().enumerate() {
            let violated = by_wire.get(&wire).unwrap().iter().any(|&index| {
                let gate = &circuit.program.linear[index];
                let value = |candidate: usize| {
                    circuit.witness[candidate]
                        + if candidate == wire {
                            B::one()
                        } else {
                            B::zero()
                        }
                };
                value(gate.out)
                    != gate.ca * value(gate.left) + gate.cb * value(gate.right) + gate.constant
            });
            assert!(violated, "unconstrained {name} coordinate {coordinate}");
        }
    }
    // Also exercise the complete host constraint checker on one mutation from
    // every group, including both metadata outputs and the scalar count.
    for (name, wires) in &compiled.groups {
        let mut changed = circuit.witness.clone();
        changed[*wires.last().unwrap()] += B::one();
        assert!(circuit.program.check(&changed).is_err(), "changed {name}");
    }
}

#[test]
fn nonzero_signed_zero_or_changed_constant_state_is_rejected_by_constraints() {
    for index in [0, 511] {
        for value in [1, 0x8000_0000, 0x7f80_0000] {
            let mut fixture = Fixture::valid();
            fixture.m[index] = value;
            assert_eq!(
                initial::compile(&fixture.witness()).err(),
                Some(initial::Error::Circuit)
            );
            let mut fixture = Fixture::valid();
            fixture.v[index] = value;
            assert_eq!(
                initial::compile(&fixture.witness()).err(),
                Some(initial::Error::Circuit)
            );
        }
    }
    for value in [1, 0x8000_0000, u32::MAX] {
        let mut fixture = Fixture::valid();
        fixture.count = value;
        assert_eq!(
            initial::compile(&fixture.witness()).err(),
            Some(initial::Error::Circuit)
        );
    }
    for index in [0, 2] {
        let mut fixture = Fixture::valid();
        fixture.scales[index] = 0x3fc0_0000;
        fixture.compute_scales[index] = 0x3fc0; //Even a correct nonunit cast is forbidden.
        assert_eq!(
            initial::compile(&fixture.witness()).err(),
            Some(initial::Error::Circuit)
        );
        let mut fixture = Fixture::valid();
        fixture.compute_scales[index] = 0x3f81;
        assert_eq!(
            initial::compile(&fixture.witness()).err(),
            Some(initial::Error::Circuit)
        );
    }
    for index in [0, 3 * layer::HISTORY - 1] {
        let mut fixture = Fixture::valid();
        fixture.histories[index] = 1; //Would round to BF16 zero but is not fresh +0.
        assert_eq!(
            initial::compile(&fixture.witness()).err(),
            Some(initial::Error::Circuit)
        );
        let mut fixture = Fixture::valid();
        fixture.compute_histories[index] = 0x8000; //Negative zero is not prescribed +0.
        assert_eq!(
            initial::compile(&fixture.witness()).err(),
            Some(initial::Error::Circuit)
        );
    }
}

#[test]
fn coherent_out_of_domain_encodings_do_not_pass_host_only_filters() {
    for value in [0x3f00_0001, 0x7f80_0000, 0x7fc0_0000] {
        for sign in [0, 0x8000_0000] {
            let mut fixture = Fixture::valid();
            fixture.masters[511] = value | sign;
            assert_eq!(
                initial::compile(&fixture.witness()).err(),
                Some(initial::Error::Circuit)
            );
        }
    }
    for value in [0x4081, 0x7f80, 0x7fc0] {
        for sign in [0, 0x8000] {
            let mut fixture = Fixture::valid();
            fixture.input[255] = value | sign;
            assert_eq!(
                initial::compile(&fixture.witness()).err(),
                Some(initial::Error::Circuit)
            );
        }
    }
}

#[test]
fn wrong_lengths_are_framing_errors_and_not_alternative_shapes() {
    for role in 0..9 {
        if role == 4 {
            continue;
        } //The count is a scalar u32 field.
        let mut fixture = Fixture::valid();
        match role {
            0 => {
                fixture.masters.pop();
            }
            1 => {
                fixture.input.pop();
            }
            2 => {
                fixture.m.pop();
            }
            3 => {
                fixture.v.pop();
            }
            5 => {
                fixture.scales.pop();
            }
            6 => {
                fixture.histories.pop();
            }
            7 => {
                fixture.compute_scales.pop();
            }
            8 => {
                fixture.compute_histories.pop();
            }
            _ => unreachable!(),
        }
        assert_eq!(
            initial::compile(&fixture.witness()).err(),
            Some(initial::Error::Shape)
        );
    }
}

#[test]
fn byte_membership_and_native_port_lifetimes_are_explicit() {
    let compiled = initial::compile(&Fixture::valid().witness()).unwrap();
    let chunks = argument::program_chunks(&compiled.circuit.program).unwrap();
    assert_eq!(chunks.len(), 1);
    assert_eq!(compiled.circuit.program.byte_queries.len(), 6_656);
    let groups = argument::approved_groups(&compiled.circuit.program, &compiled.groups).unwrap();
    assert_eq!(groups.len(), 10);
    let ports = step_layout::plan(compiled.circuit.program.wires, &groups).unwrap();
    assert_eq!(ports.variables, 19);
    assert_eq!(step_layout::batch_count(&ports).unwrap(), 2);
    assert_eq!(step_layout::joint_root_count(&ports, 0).unwrap(), 10);
    assert_eq!(step_layout::joint_root_count(&ports, 1).unwrap(), 2);
    assert_eq!(step_layout::port_openings(&ports).unwrap(), 3);
    assert!(step_layout::port_openings(&ports).unwrap() <= pcs::MAX_NATIVE_OPENINGS);
    for &wire in compiled.circuit.program.byte_queries.iter().take(2) {
        let mut changed = compiled.circuit.witness.clone();
        changed[wire] = B::from(256u32);
        assert!(compiled.circuit.program.check(&changed).is_err());
    }
}

#[test]
fn stage_context_binds_the_whole_approved_layer_envelope() {
    let original = statement();
    let context = initial::context(&original).unwrap();
    assert_eq!(context.len(), 32);
    assert_eq!(
        context,
        layer::stage_context(&original, layer::Stage::FreshDomainAndComputeState).unwrap()
    );
    let mut changed = original.clone();
    changed.run[0] ^= 1;
    assert_ne!(initial::context(&changed).unwrap(), context);
    let mut changed = original.clone();
    changed.boundaries[layer::Role::NextMasterFp32 as usize]
        .root
        .commitment
        .root[0] ^= 0x80;
    assert_ne!(initial::context(&changed).unwrap(), context);
    let mut changed = original;
    changed.profile[0] ^= 1;
    assert_eq!(initial::context(&changed), Err(initial::Error::Statement));
}
