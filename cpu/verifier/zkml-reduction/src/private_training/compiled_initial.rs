//! Fresh-state/domain proof for the frozen compiled CPU linear component.
//!
//! This stage checks raw encodings, not field-valued proxies for model values.
//! Original FP32 masters and BF16 inputs admit their bounded signed zeros and
//! subnormals. Every optimizer/history/count word must be the prescribed +zero;
//! all scales must be +one in the prescribed storage/compute format.
//!
//! The metadata casts need no generic floating-point gadgets here: proving
//! FP32 +0 -> BF16 +0 and FP32 +1 -> BF16 +1 by their exact constant encodings
//! proves their RNE conversions on this fresh-state domain. This shortcut does
//! not extend to arbitrary nonzero histories or nonunit scales.
//!
//! The shared argument supplies masked arithmetic, byte/wire LogUp and native
//! hiding PCS joins. This stage inherits that backend's conditional security
//! premises; it neither proves another layer stage nor establishes whole-chain
//! privacy/soundness or a native-binary refinement theorem.

use super::{argument, arithmetic::Circuit, compiled_layer as layer};
use crate::adamw_ssa::{Program, Wire};
use crate::goldilocks::Goldilocks as B;
use ark_ff::One;

pub const ROLES: [layer::Role; 9] = [
    layer::Role::MasterFp32,
    layer::Role::InputBf16,
    layer::Role::InitialAdamM,
    layer::Role::InitialAdamV,
    layer::Role::InitialAdamCount,
    layer::Role::InitialScalesFp32,
    layer::Role::InitialHistoriesFp32,
    layer::Role::ComputeScalesBf16,
    layer::Role::ComputeHistoriesBf16,
];

#[derive(Clone, Copy)]
pub struct Witness<'a> {
    pub masters: &'a [u32],
    pub input: &'a [u16],
    pub m: &'a [u32],
    pub v: &'a [u32],
    /// Raw signed-i32 count encoding; fresh-state count is exactly zero.
    pub count: u32,
    pub scales: &'a [u32],
    pub histories: &'a [u32],
    pub compute_scales: &'a [u16],
    pub compute_histories: &'a [u16],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Circuit,
    Statement,
    Proof,
}

pub struct Compiled {
    pub circuit: Circuit,
    /// Exact ROLES order, with each committed word represented independently.
    pub groups: Vec<(String, Vec<Wire>)>,
}

fn shape(w: &Witness<'_>) -> Result<(), Error> {
    for (actual, expected) in [
        (w.masters.len(), layer::N * layer::K),
        (w.input.len(), layer::M * layer::K),
        (w.m.len(), layer::N * layer::K),
        (w.v.len(), layer::N * layer::K),
        (w.scales.len(), 3),
        (w.histories.len(), 3 * layer::HISTORY),
        (w.compute_scales.len(), 3),
        (w.compute_histories.len(), 3 * layer::HISTORY),
    ] {
        if actual != expected {
            return Err(Error::Shape);
        }
    }
    Ok(())
}

/// Byte-limb range reconstruction is below2^32, hence below the field modulus.
/// A partial final byte is checked with both b and2^(8-width)*b memberships.
/// No host-only range predicate is used to accept a private value.
fn unsigned_range(c: &mut Circuit, value: u32, bits: usize) -> Wire {
    debug_assert!((1..=32).contains(&bits));
    let value_wire = c.alloc(B::from(value));
    let mut equation = vec![(value_wire, -B::one())];
    for offset in (0..bits).step_by(8) {
        let width = (bits - offset).min(8);
        let limb = c.alloc(B::from((value >> offset) & ((1u32 << width) - 1)));
        c.program.byte_queries.push(limb);
        if width < 8 {
            let scaled = c.linear(vec![(limb, B::from(1u32 << (8 - width)))]);
            c.program.byte_queries.push(scaled);
        }
        equation.push((limb, B::from(1u32 << offset)));
    }
    c.assert_zero(equation);
    value_wire
}

/// For finite positive floats, unsigned encoding order equals numerical order.
/// Constrain sign to a bit, raw=2^(width-1)*sign+magnitude, and
/// magnitude+nonnegative_slack=bound. Both summands are width-1-bit integers,
/// so a negative slack cannot be disguised by modular-field wraparound.
fn bounded_encoding(c: &mut Circuit, raw: u32, width: usize, bound: u32) -> Wire {
    let raw_wire = c.alloc(B::from(raw));
    let sign_value = raw >> (width - 1);
    let sign = c.alloc(B::from(sign_value));
    c.assert_product(
        vec![(sign, B::one())],
        vec![(sign, B::one()), (0, -B::one())],
        vec![],
    );
    let magnitude = raw & ((1u32 << (width - 1)) - 1);
    let magnitude_wire = unsigned_range(c, magnitude, width - 1);
    let slack = unsigned_range(c, bound.wrapping_sub(magnitude), width - 1);
    c.assert_zero(vec![
        (raw_wire, B::one()),
        (sign, -B::from(1u32 << (width - 1))),
        (magnitude_wire, -B::one()),
    ]);
    c.assert_zero(vec![
        (magnitude_wire, B::one()),
        (slack, B::one()),
        (0, -B::from(bound)),
    ]);
    raw_wire
}

fn constant_words(
    c: &mut Circuit,
    values: impl IntoIterator<Item = u32>,
    expected: u32,
) -> Vec<Wire> {
    values
        .into_iter()
        .map(|value| {
            let wire = c.alloc(B::from(value));
            c.assert_zero(vec![(wire, B::one()), (0, -B::from(expected))]);
            wire
        })
        .collect()
}

/// Shape errors are host framing checks. Bounds/constants are actual circuit
/// equations and byte memberships; invalid assignments return Error::Circuit
/// only after checking those equations, rather than a host domain filter.
pub fn compile(w: &Witness<'_>) -> Result<Compiled, Error> {
    shape(w)?;
    let mut circuit = Circuit::new();
    let masters = w
        .masters
        .iter()
        .map(|&raw| bounded_encoding(&mut circuit, raw, 32, 0x3f00_0000))
        .collect::<Vec<_>>();
    let input = w
        .input
        .iter()
        .map(|&raw| bounded_encoding(&mut circuit, raw as u32, 16, 0x4080))
        .collect::<Vec<_>>();
    let m = constant_words(&mut circuit, w.m.iter().copied(), 0);
    let v = constant_words(&mut circuit, w.v.iter().copied(), 0);
    let count = constant_words(&mut circuit, [w.count], 0);
    let scales = constant_words(&mut circuit, w.scales.iter().copied(), 0x3f80_0000);
    let histories = constant_words(&mut circuit, w.histories.iter().copied(), 0);
    let compute_scales = constant_words(
        &mut circuit,
        w.compute_scales.iter().map(|&raw| raw as u32),
        0x3f80,
    );
    let compute_histories = constant_words(
        &mut circuit,
        w.compute_histories.iter().map(|&raw| raw as u32),
        0,
    );
    let wires = [
        masters,
        input,
        m,
        v,
        count,
        scales,
        histories,
        compute_scales,
        compute_histories,
    ];
    let groups = ROLES
        .into_iter()
        .zip(wires)
        .map(|(role, wires)| (layer::role_spec(role).name.to_owned(), wires))
        .collect();
    circuit.check().map_err(|_| Error::Circuit)?;
    argument::program_chunks(&circuit.program).map_err(|_| Error::Circuit)?;
    Ok(Compiled { circuit, groups })
}

/// Reconstruct the fixed approved equations with dummy private values. These
/// zeros/ones select no branches or coefficients and are discarded afterward.
pub fn approved() -> Result<(Program, Vec<(String, Vec<Wire>)>), Error> {
    let masters = vec![0; layer::N * layer::K];
    let input = vec![0; layer::M * layer::K];
    let zero_moments = vec![0; layer::N * layer::K];
    let scales = [0x3f80_0000; 3];
    let histories = vec![0; 3 * layer::HISTORY];
    let compute_scales = [0x3f80; 3];
    let compute_histories = vec![0; 3 * layer::HISTORY];
    let compiled = compile(&Witness {
        masters: &masters,
        input: &input,
        m: &zero_moments,
        v: &zero_moments,
        count: 0,
        scales: &scales,
        histories: &histories,
        compute_scales: &compute_scales,
        compute_histories: &compute_histories,
    })?;
    Ok((compiled.circuit.program, compiled.groups))
}

pub fn context(expected: &layer::Statement) -> Result<Vec<u8>, Error> {
    layer::stage_context(expected, layer::Stage::FreshDomainAndComputeState)
        .map(|bytes| bytes.to_vec())
        .map_err(|_| Error::Statement)
}

/// The expected full-layer statement is independently approved by the auditor.
/// Its entire identity is bound into this stage's challenges, while these nine
/// retained physical roots are the arithmetic boundary targets in ROLES order.
pub fn verify(expected: &layer::Statement, proof: &argument::Proof) -> Result<(), Error> {
    let context = context(expected)?;
    let (program, groups) = approved()?;
    let targets = ROLES
        .into_iter()
        .map(|role| expected.boundaries[role as usize].root.clone())
        .collect::<Vec<_>>();
    argument::verify(&program, &groups, &targets, &context, proof).map_err(|_| Error::Proof)
}
