//! Native private input relations for the frozen tiny792 CPU transformer.
//!
//! Each packet uses the real SSA/GKR, indexed LogUp, and hiding native PCS
//! argument. The verifier rebuilds its fixed program and port map without any
//! prover-supplied circuit. These components do not accept a full training step.
//! Fresh constants are raw FP32/i32 words: +zero is not negative zero.
use super::{argument, arithmetic::Circuit, tiny_transformer as tiny};
use crate::adamw_native_private_pcs::Root;
use crate::adamw_ssa::{Program, Wire};
use crate::goldilocks::Goldilocks as B;
use crate::hash_pcs::LigeroCommitment;
use ark_ff::One;
use sha2::{Digest, Sha256};

pub const PARAMETER_WORDS: usize = 792;
pub const FP8_STATE_WORDS: usize = 3075;
pub const LEARNING_RATE_BITS: u32 = 0x3a1d_4952;
pub const FP32_ONE: u32 = 0x3f80_0000;
pub const DOMAIN: &[u8] = b"MARIN-TINY792-NATIVE-PRIVATE-INPUT-v1\0";

/// Component identifiers also retained for standalone circuit diagnostics.
/// The canonical package event policy is `components_for`; fresh initialization
/// predicates are already enforced in authenticated numerical packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Component {
    TokenBinding,
    FreshOptimizer,
    FreshFp8(u8),
    TrainingKeySplit,
}
/// Current fresh package inputs. Initialization constants are checked by the
/// complete numerical graph and its unchanged source/page/port joins.
pub const COMPONENTS: [Component; 2] = [Component::TokenBinding, Component::TrainingKeySplit];
/// Historical component programs remain available for differential tests and
/// before/after cost pilots. They do not authorize extra current-package events.
pub const DIAGNOSTIC_COMPONENTS: [Component; 11] = [
    Component::TokenBinding,
    Component::FreshOptimizer,
    Component::FreshFp8(0),
    Component::FreshFp8(1),
    Component::FreshFp8(2),
    Component::FreshFp8(3),
    Component::FreshFp8(4),
    Component::FreshFp8(5),
    Component::FreshFp8(6),
    Component::FreshFp8(7),
    Component::TrainingKeySplit,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Component,
    Shape,
    Circuit,
    Statement,
    Proof,
}

pub struct Compiled {
    pub circuit: Circuit,
    /// Exactly `expected_roles(component)` order; every logical word is bound.
    pub groups: Vec<(String, Vec<Wire>)>,
}

/// Both numerical graphs check counters, LR and every FP8 state word; the fresh
/// graph additionally constrains every Adam moment to raw positive zero. Source
/// joins authenticate those exact endpoint words before all numerical packets.
/// Only token/label binding and the integer key split require separate packets.
/// A complete package still requires every source/port join and arithmetic
/// event: omission of a fresh-constant packet never permits omission of its
/// existing numerical assertion or its authenticated source connection.
pub fn components_for(step: tiny::ExecutionStep) -> &'static [Component] {
    const CARRIED: &[Component] = &[Component::TokenBinding, Component::TrainingKeySplit];
    match step {
        tiny::ExecutionStep::Fresh => &COMPONENTS,
        tiny::ExecutionStep::CarriedSecond => CARRIED,
    }
}

pub fn expected_roles(component: Component) -> Result<Vec<tiny::Role>, Error> {
    use tiny::Role::*;
    Ok(match component {
        Component::TokenBinding => vec![Tokens, Labels],
        Component::FreshOptimizer => vec![
            InitialAdamM,
            InitialAdamV,
            InitialCounters,
            InitialLearningRate,
        ],
        Component::FreshFp8(module) if module < 8 => vec![InitialFp8State(module)],
        Component::FreshFp8(_) => return Err(Error::Component),
        Component::TrainingKeySplit => vec![InitialTrainingKey, NextTrainingKey],
    })
}

fn word_count(role: tiny::Role) -> Result<usize, Error> {
    tiny::role_specs()
        .into_iter()
        .find(|spec| spec.role == role)
        .map(|spec| spec.words)
        .ok_or(Error::Component)
}

fn constant(c: &mut Circuit, raw: u32, expected: u32) -> Wire {
    let wire = c.alloc(B::from(raw));
    c.assert_zero(vec![(wire, B::one()), (0, -B::from(expected))]);
    wire
}

/// Exactly three constrained bits reconstruct each raw i32 token. All sums
/// are below the field modulus, ruling out negative IDs and modular aliases.
fn token(c: &mut Circuit, raw: u32) -> Wire {
    let wire = c.alloc(B::from(raw));
    let mut equation = vec![(wire, -B::one())];
    for shift in 0..3 {
        let bit = c.alloc(B::from((raw >> shift) & 1));
        c.assert_product(
            vec![(bit, B::one())],
            vec![(bit, B::one()), (0, -B::one())],
            vec![],
        );
        equation.push((bit, B::from(1u32 << shift)));
    }
    c.assert_zero(equation);
    wire
}

#[derive(Clone, Copy)]
struct U32Word {
    raw: u32,
    wire: Wire,
    /// Least-significant bit first. All input bits are boolean-constrained;
    /// XOR and rotation preserve that property through their equations.
    bits: [Wire; 32],
}
fn bit(c: &mut Circuit, raw: u32) -> Wire {
    let wire = c.alloc(B::from(raw));
    c.assert_product(
        vec![(wire, B::one())],
        vec![(wire, B::one()), (0, -B::one())],
        vec![],
    );
    wire
}
fn u32_word(c: &mut Circuit, raw: u32) -> U32Word {
    let wire = c.alloc(B::from(raw));
    let bits = std::array::from_fn(|shift| bit(c, (raw >> shift) & 1));
    let mut equation = vec![(wire, -B::one())];
    equation.extend(
        bits.iter()
            .enumerate()
            .map(|(shift, &bit)| (bit, B::from(1u64 << shift))),
    );
    c.assert_zero(equation);
    U32Word { raw, wire, bits }
}
fn word_from_bits(c: &mut Circuit, raw: u32, bits: [Wire; 32]) -> U32Word {
    let wire = c.linear(
        bits.iter()
            .enumerate()
            .map(|(shift, &bit)| (bit, B::from(1u64 << shift)))
            .collect(),
    );
    U32Word { raw, wire, bits }
}
fn fixed_word(c: &mut Circuit, raw: u32) -> U32Word {
    U32Word {
        raw,
        wire: c.linear(vec![(0, B::from(raw))]),
        bits: std::array::from_fn(|shift| if raw >> shift & 1 == 1 { 0 } else { 1 }),
    }
}
fn add32(c: &mut Circuit, a: U32Word, b: U32Word) -> U32Word {
    let sum = u64::from(a.raw) + u64::from(b.raw);
    let out = u32_word(c, sum as u32);
    let carry = bit(c, (sum >> 32) as u32);
    // Every term has a 32-bit range, carry is boolean, and the integer
    // equation fits below 2^33: no field wrap can emulate a wrong u32 sum.
    c.assert_zero(vec![
        (a.wire, B::one()),
        (b.wire, B::one()),
        (out.wire, -B::one()),
        (carry, -B::from(1u64 << 32)),
    ]);
    out
}
fn xor32(c: &mut Circuit, a: U32Word, b: U32Word) -> U32Word {
    let bits = std::array::from_fn(|shift| {
        let product = c.alloc(B::from(((a.raw >> shift) & (b.raw >> shift)) & 1));
        c.assert_product(
            vec![(a.bits[shift], B::one())],
            vec![(b.bits[shift], B::one())],
            vec![(product, B::one())],
        );
        c.linear(vec![
            (a.bits[shift], B::one()),
            (b.bits[shift], B::one()),
            (product, -B::from(2u32)),
        ])
    });
    word_from_bits(c, a.raw ^ b.raw, bits)
}
fn rotate_left(c: &mut Circuit, a: U32Word, rotation: u32) -> U32Word {
    let bits = std::array::from_fn(|shift| a.bits[(shift + 32 - rotation as usize) % 32]);
    word_from_bits(c, a.raw.rotate_left(rotation), bits)
}

/// Diagnostic witness oracle for the native returned second split key. It is
/// not used by the verifier as evidence: `compile` constrains every operation.
/// JAX's frozen partitionable split hashes (count_hi=0,count_lo=1) for key 1.
/// Source: jax/_src/random/threefry2x32.py, pinned SHA-256
/// 2c7097b7054716a8c1909bdbbc97b40efb950572991006f16659c5d228a710c4;
/// optimized HLO stacks the two hash words and returns row 1. The unused row
/// 0 is the loss key; this no-dropout numerical kernel does not consume it.
pub fn next_training_key(key: [u32; 2]) -> [u32; 2] {
    let ks = [key[0], key[1], key[0] ^ key[1] ^ 0x1bd1_1bda];
    let rotations = [[13, 15, 26, 6], [17, 29, 16, 24]];
    let mut x = [ks[0], ks[1].wrapping_add(1)];
    for block in 0..5 {
        for rotation in rotations[block % 2] {
            x[0] = x[0].wrapping_add(x[1]);
            x[1] = x[1].rotate_left(rotation) ^ x[0];
        }
        x[0] = x[0].wrapping_add(ks[(block + 1) % 3]);
        x[1] = x[1]
            .wrapping_add(ks[(block + 2) % 3])
            .wrapping_add(block as u32 + 1);
    }
    x
}

fn key_split(c: &mut Circuit, input: &[u32], output: &[u32]) -> Vec<Vec<Wire>> {
    let key = [u32_word(c, input[0]), u32_word(c, input[1])];
    let parity = fixed_word(c, 0x1bd1_1bda);
    let key_xor = xor32(c, key[0], key[1]);
    let third = xor32(c, key_xor, parity);
    let ks = [key[0], key[1], third];
    let one = fixed_word(c, 1);
    let mut x = [key[0], add32(c, key[1], one)];
    let rotations = [[13, 15, 26, 6], [17, 29, 16, 24]];
    for block in 0..5 {
        for rotation in rotations[block % 2] {
            x[0] = add32(c, x[0], x[1]);
            let rotated = rotate_left(c, x[1], rotation);
            x[1] = xor32(c, x[0], rotated);
        }
        x[0] = add32(c, x[0], ks[(block + 1) % 3]);
        x[1] = add32(c, x[1], ks[(block + 2) % 3]);
        let count = fixed_word(c, block as u32 + 1);
        x[1] = add32(c, x[1], count);
    }
    let returned = output
        .iter()
        .enumerate()
        .map(|(index, &raw)| {
            let wire = c.alloc(B::from(raw));
            c.assert_zero(vec![(wire, B::one()), (x[index].wire, -B::one())]);
            wire
        })
        .collect();
    vec![key.iter().map(|word| word.wire).collect(), returned]
}

/// Framing is checked on the host; every private value condition is an actual
/// circuit equation. No host range/constant predicate substitutes for a gate.
pub fn compile(component: Component, words: &[&[u32]]) -> Result<Compiled, Error> {
    let roles = expected_roles(component)?;
    if roles.len() != words.len() {
        return Err(Error::Shape);
    }
    for (&role, values) in roles.iter().zip(words) {
        if values.len() != word_count(role)? {
            return Err(Error::Shape);
        }
    }
    let mut circuit = Circuit::new();
    let values = match component {
        Component::TokenBinding => {
            let tokens = words[0]
                .iter()
                .map(|&raw| token(&mut circuit, raw))
                .collect::<Vec<_>>();
            let labels = words[1]
                .iter()
                .map(|&raw| circuit.alloc(B::from(raw)))
                .collect::<Vec<_>>();
            for i in 0..4 {
                // The fourth label is still the native wraparound value;
                // the public objective mask [1,1,1,0] excludes it from loss.
                circuit.assert_zero(vec![
                    (labels[i], B::one()),
                    (tokens[(i + 1) % 4], -B::one()),
                ]);
            }
            vec![tokens, labels]
        }
        Component::FreshOptimizer => words
            .iter()
            .enumerate()
            .map(|(index, values)| {
                let expected = if index == 3 { LEARNING_RATE_BITS } else { 0 };
                values
                    .iter()
                    .map(|&raw| constant(&mut circuit, raw, expected))
                    .collect()
            })
            .collect(),
        Component::FreshFp8(_) => vec![
            words[0]
                .iter()
                .enumerate()
                .map(|(index, &raw)| {
                    // Native packed layout: three scales, then three 1024
                    // element histories. Inactive head starts fresh too.
                    constant(&mut circuit, raw, if index < 3 { FP32_ONE } else { 0 })
                })
                .collect(),
        ],
        Component::TrainingKeySplit => key_split(&mut circuit, words[0], words[1]),
    };
    let groups = roles
        .into_iter()
        .zip(values)
        .map(|(role, wires)| (format!("{role:?}"), wires))
        .collect::<Vec<_>>();
    circuit.check().map_err(|_| Error::Circuit)?;
    argument::program_chunks(&circuit.program).map_err(|_| Error::Circuit)?;
    super::step_layout::plan(circuit.program.wires, &groups).map_err(|_| Error::Shape)?;
    Ok(Compiled { circuit, groups })
}

/// Rebuild from fixed policy and dummy assignments only. Private token values
/// select neither coefficients, gates, port positions, nor program branches.
pub fn approved(component: Component) -> Result<(Program, Vec<(String, Vec<Wire>)>), Error> {
    let roles = expected_roles(component)?;
    let mut values = roles
        .iter()
        .map(|&role| {
            let mut words = vec![0; word_count(role)?];
            match role {
                tiny::Role::InitialLearningRate => words[0] = LEARNING_RATE_BITS,
                tiny::Role::InitialFp8State(_) => words[..3].fill(FP32_ONE),
                _ => {}
            }
            Ok(words)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    if component == Component::TrainingKeySplit {
        values[1] = next_training_key([0, 0]).to_vec();
    }
    let slices = values.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let compiled = compile(component, &slices)?;
    Ok((compiled.circuit.program, compiled.groups))
}

/// Bind the new native profile, entire independently expected public statement
/// (including all roots and run identity), and this packet's component ID.
pub fn context(expected: &tiny::Statement, component: Component) -> Result<Vec<u8>, Error> {
    expected_roles(component)?;
    tiny::validate_statement(expected).map_err(|_| Error::Statement)?;
    if !components_for(tiny::execution_step(expected).map_err(|_| Error::Statement)?)
        .contains(&component)
    {
        return Err(Error::Component);
    }
    let id = match component {
        Component::TokenBinding => [0, 0],
        Component::FreshOptimizer => [1, 0],
        Component::FreshFp8(module) => [2, module],
        Component::TrainingKeySplit => [3, 0],
    };
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(expected.profile);
    h.update(expected.to_bytes());
    h.update(id);
    let mut out = DOMAIN.to_vec();
    out.extend_from_slice(&h.finalize());
    Ok(out)
}

/// Explicit proof-mask profile binding. SeparateV1 preserves its historical
/// context byte for byte; PackedV1 has a disjoint domain and cannot borrow a
/// legacy input proof merely by changing stream transport metadata.
pub fn context_with_profile(
    expected: &tiny::Statement,
    component: Component,
    profile: crate::adamw_logup_gkr::MaskProfile,
) -> Result<Vec<u8>, Error> {
    let ordinary = context(expected, component)?;
    match profile {
        crate::adamw_logup_gkr::MaskProfile::SeparateV1 => Ok(ordinary),
        crate::adamw_logup_gkr::MaskProfile::PackedV1 => {
            let mut h = Sha256::new();
            h.update(b"MARIN-TINY792-NATIVE-PRIVATE-INPUT-PACKED-v1\0");
            h.update(ordinary);
            Ok(h.finalize().to_vec())
        }
    }
}

pub fn targets(expected: &tiny::Statement, component: Component) -> Result<Vec<Root>, Error> {
    tiny::validate_statement(expected).map_err(|_| Error::Statement)?;
    expected_roles(component)?
        .into_iter()
        .map(|role| {
            let root = &expected
                .boundaries
                .iter()
                .find(|boundary| boundary.role == role)
                .ok_or(Error::Statement)?
                .root;
            Ok(Root {
                variables: root.variables,
                commitment: LigeroCommitment::with_hiding(root.root, root.hide),
            })
        })
        .collect()
}

/// Verify only this component. Successful input verification does not accept
/// missing model, loss, backward, clipping, or optimizer arithmetic.
pub fn verify(
    expected: &tiny::Statement,
    component: Component,
    proof: &argument::Proof,
) -> Result<(), Error> {
    verify_with_profile(
        expected,
        component,
        proof,
        crate::adamw_logup_gkr::MaskProfile::SeparateV1,
    )
}

/// Check an input packet under the caller-approved mask profile; this still
/// verifies only that packet, never a whole step or chain.
pub fn verify_with_profile(
    expected: &tiny::Statement,
    component: Component,
    proof: &argument::Proof,
    profile: crate::adamw_logup_gkr::MaskProfile,
) -> Result<(), Error> {
    let context = context_with_profile(expected, component, profile)?;
    let (program, groups) = approved(component)?;
    argument::verify_with_profile(
        &program,
        &groups,
        &targets(expected, component)?,
        &context,
        proof,
        profile,
    )
    .map_err(|_| Error::Proof)
}

#[cfg(test)]
mod mask_profile_context_tests {
    use super::*;
    use crate::adamw_logup_gkr::MaskProfile;
    #[test]
    fn input_profile_context_is_explicit_and_preserves_the_separate_context() {
        let roots = (0u8..35)
            .map(|i| Root {
                variables: crate::adamw_native_private_pcs::MIN_VARIABLES,
                commitment: LigeroCommitment::with_hiding([i + 1; 32], true),
            })
            .collect::<Vec<_>>();
        let first = tiny::statement_with_roots([0x93; 32], &roots).unwrap();
        let other = tiny::statement_with_roots([0x94; 32], &roots).unwrap();
        let mut seen = std::collections::HashSet::new();
        for component in COMPONENTS {
            let original = context(&first, component).unwrap();
            assert_eq!(
                context_with_profile(&first, component, MaskProfile::SeparateV1).unwrap(),
                original
            );
            let packed = context_with_profile(&first, component, MaskProfile::PackedV1).unwrap();
            assert_eq!(packed.len(), 32);
            assert_ne!(packed, original);
            assert!(seen.insert(packed.clone()));
            assert_ne!(
                packed,
                context_with_profile(&other, component, MaskProfile::PackedV1).unwrap()
            );
            assert_eq!(
                targets(&first, component).unwrap().len(),
                expected_roles(component).unwrap().len()
            );
        }
        assert!(
            context_with_profile(&first, Component::FreshFp8(8), MaskProfile::PackedV1).is_err()
        );
    }
}
