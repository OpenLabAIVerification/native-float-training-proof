//! Fresh FP8 metadata overwrite for the frozen compiled CPU linear component.
//!
//! Metadata order is input, kernel, output-gradient. Amax reads the ORIGINAL
//! BF16 input, staged BF16 weight and public ORIGINAL BF16 seed, before FP8
//! quantization. Positive raw BF16 ordering gives the exact finite maximum;
//! a subnormal maximum is flushed to +0 before exact FP32 widening. Running
//! maximum choices, unsigned comparisons and every output head/tail are gates.
//!
//! This fresh-state stage constrains old compute histories to +0 and scales to
//! +1. New scales remain FP32 +1; each length-1024 history gets amax in slot0
//! and +0 elsewhere. It does not implement arbitrary-state/resume semantics or
//! establish native-binary refinement or whole-layer security by itself.
use super::{argument, arithmetic::Circuit, compiled_layer as layer, step_layout};
use crate::adamw_native_private_pcs::Root;
use crate::adamw_ssa::{Program, Wire};
use crate::goldilocks::Goldilocks as B;
use ark_ff::One;
use sha2::{Digest, Sha256};

pub const INPUT_WORDS: usize = layer::M * layer::K;
pub const WEIGHT_WORDS: usize = layer::N * layer::K;
pub const SCALE_WORDS: usize = 3;
pub const HISTORY_WORDS: usize = SCALE_WORDS * layer::HISTORY;
pub const UNIT_BF16: u16 = 0x3f80;
pub const UNIT_FP32: u32 = 0x3f80_0000;
pub const ROLES: [layer::Role; 6] = [
    layer::Role::InputBf16,
    layer::Role::WeightBf16Expanded,
    layer::Role::ComputeScalesBf16,
    layer::Role::ComputeHistoriesBf16,
    layer::Role::OverwriteScalesFp32,
    layer::Role::OverwriteHistoriesFp32,
];

#[derive(Clone, Copy)]
pub struct Witness<'a> {
    pub input: &'a [u16],
    pub weights_bf16_expanded: &'a [u32],
    pub compute_scales: &'a [u16],
    pub compute_histories: &'a [u16],
    pub overwrite_scales: &'a [u32],
    pub overwrite_histories: &'a [u32],
}
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<Wire>)>,
    /// Private witness helpers: nonnegative FTZ-cleaned BF16 maxima, in
    /// input/kernel/output-gradient order. Never default public receipt fields.
    pub amax_bf16: [u16; SCALE_WORDS],
}
pub type Proof = argument::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Circuit,
    Statement,
    Proof,
}

fn shape(w: &Witness<'_>) -> Result<(), Error> {
    for (actual, expected) in [
        (w.input.len(), INPUT_WORDS),
        (w.weights_bf16_expanded.len(), WEIGHT_WORDS),
        (w.compute_scales.len(), SCALE_WORDS),
        (w.compute_histories.len(), HISTORY_WORDS),
        (w.overwrite_scales.len(), SCALE_WORDS),
        (w.overwrite_histories.len(), HISTORY_WORDS),
    ] {
        if actual != expected {
            return Err(Error::Shape);
        }
    }
    Ok(())
}
fn bit(c: &mut Circuit, value: bool) -> Wire {
    let wire = c.alloc(B::from(u64::from(value)));
    c.assert_product(
        vec![(wire, B::one())],
        vec![(wire, B::one()), (0, -B::one())],
        vec![],
    );
    wire
}
fn range(c: &mut Circuit, value: u32, bits: usize) -> Wire {
    debug_assert!((1..=16).contains(&bits));
    let raw = c.alloc(B::from(value));
    let mut equation = vec![(raw, -B::one())];
    for offset in (0..bits).step_by(8) {
        let width = (bits - offset).min(8);
        let byte = c.alloc(B::from((value >> offset) & ((1u32 << width) - 1)));
        c.program.byte_queries.push(byte);
        if width < 8 {
            let scaled = c.linear(vec![(byte, B::from(1u32 << (8 - width)))]);
            c.program.byte_queries.push(scaled);
        }
        equation.push((byte, B::from(1u32 << offset)));
    }
    c.assert_zero(equation);
    raw
}
/// All reconstructed integers and comparison sums are <2^17, so unsigned
/// inequalities cannot be satisfied by wrapping the Goldilocks modulus.
fn bounded_bf16(c: &mut Circuit, raw: u16, bound: u16) -> (Wire, Wire) {
    let raw_wire = c.alloc(B::from(u32::from(raw)));
    let sign = bit(c, raw >> 15 != 0);
    let magnitude = range(c, u32::from(raw & 0x7fff), 15);
    let slack = range(
        c,
        u32::from(bound).wrapping_sub(u32::from(raw & 0x7fff)),
        15,
    );
    c.assert_zero(vec![
        (raw_wire, B::one()),
        (sign, -B::from(1u32 << 15)),
        (magnitude, -B::one()),
    ]);
    c.assert_zero(vec![
        (magnitude, B::one()),
        (slack, B::one()),
        (0, -B::from(u32::from(bound))),
    ]);
    (raw_wire, magnitude)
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
fn maximum(c: &mut Circuit, values: &[(Wire, u16)]) -> (Wire, u16) {
    let mut previous = 1; // Approved +zero wire.
    let mut hint = 0u16;
    for &(current, value) in values {
        let next_hint = hint.max(value);
        let next = range(c, u32::from(next_hint), 15);
        let previous_slack = range(c, u32::from(next_hint - hint), 15);
        let current_slack = range(c, u32::from(next_hint - value), 15);
        c.assert_zero(vec![
            (next, B::one()),
            (previous, -B::one()),
            (previous_slack, -B::one()),
        ]);
        c.assert_zero(vec![
            (next, B::one()),
            (current, -B::one()),
            (current_slack, -B::one()),
        ]);
        // Together with both nonnegative slacks, selecting one endpoint
        // proves next=max(previous,current), including ties. Each factor's
        // integer magnitude is <2^15; the product is <2^30 < the modulus.
        c.assert_product(
            vec![(next, B::one()), (previous, -B::one())],
            vec![(next, B::one()), (current, -B::one())],
            vec![],
        );
        previous = next;
        hint = next_hint;
    }
    (previous, hint)
}
fn flush_amax(c: &mut Circuit, maximum: Wire, hint: u16) -> (Wire, u16) {
    let tiny = bit(c, hint < 0x0080);
    let difference = range(c, u32::from(hint.wrapping_sub(0x0080)), 16);
    // The raw unsigned max comparison is constrained, not a secret host branch.
    c.assert_zero(vec![
        (maximum, B::one()),
        (0, -B::from(0x0080u32)),
        (difference, -B::one()),
        (tiny, B::from(1u32 << 16)),
    ]);
    let cleaned_hint = if hint < 0x0080 { 0 } else { hint };
    let cleaned = c.alloc(B::from(u32::from(cleaned_hint)));
    c.assert_product(
        vec![(maximum, B::one())],
        vec![(0, B::one()), (tiny, -B::one())],
        vec![(cleaned, B::one())],
    );
    (cleaned, cleaned_hint)
}
fn preflight(circuit: &Circuit, groups: &[(String, Vec<Wire>)]) -> Result<(), Error> {
    let chunks = argument::program_chunks(&circuit.program).map_err(|_| Error::Circuit)?;
    for chunk in chunks {
        let trace = crate::adamw_ssa_gkr::trace_variables(&chunk).map_err(|_| Error::Circuit)?;
        if 1usize
            .checked_shl((trace + 3) as u32)
            .is_none_or(|n| n > 1usize << crate::adamw_wire_logup::MAX_VARIABLES)
        {
            return Err(Error::Circuit);
        }
    }
    let approved =
        argument::approved_groups(&circuit.program, groups).map_err(|_| Error::Circuit)?;
    let layout = step_layout::plan(circuit.program.wires, &approved).map_err(|_| Error::Circuit)?;
    step_layout::port_openings(&layout).map_err(|_| Error::Circuit)?;
    Ok(())
}

/// Input and claimed output arrays are all private ports. Only their framing
/// is checked on the host; actual domain, maximum, FTZ and constant rules are
/// circuit equations. Valid private data always yield the same program/maps.
pub fn compile(w: &Witness<'_>) -> Result<Compiled, Error> {
    shape(w)?;
    let mut circuit = Circuit::new();
    let mut input_wires = Vec::with_capacity(INPUT_WORDS);
    let mut input_magnitudes = Vec::with_capacity(INPUT_WORDS);
    for &raw in w.input {
        let (wire, magnitude) = bounded_bf16(&mut circuit, raw, 0x4080);
        input_wires.push(wire);
        input_magnitudes.push((magnitude, raw & 0x7fff));
    }
    let mut weight_wires = Vec::with_capacity(WEIGHT_WORDS);
    let mut weight_magnitudes = Vec::with_capacity(WEIGHT_WORDS);
    for &raw in w.weights_bf16_expanded {
        let expanded = circuit.alloc(B::from(raw));
        let bf16 = (raw >> 16) as u16;
        let (word, magnitude) = bounded_bf16(&mut circuit, bf16, 0x3f00);
        circuit.assert_zero(vec![(expanded, B::one()), (word, -B::from(1u32 << 16))]);
        weight_wires.push(expanded);
        weight_magnitudes.push((magnitude, bf16 & 0x7fff));
    }
    let compute_scales = constant_words(
        &mut circuit,
        w.compute_scales.iter().map(|&raw| u32::from(raw)),
        u32::from(UNIT_BF16),
    );
    let compute_histories = constant_words(
        &mut circuit,
        w.compute_histories.iter().map(|&raw| u32::from(raw)),
        0,
    );
    let overwrite_scales =
        constant_words(&mut circuit, w.overwrite_scales.iter().copied(), UNIT_FP32);
    // Domain/state rejection precedes max hints; this changes no valid topology.
    circuit.check().map_err(|_| Error::Circuit)?;
    let (input_max, input_hint) = maximum(&mut circuit, &input_magnitudes);
    let (weight_max, weight_hint) = maximum(&mut circuit, &weight_magnitudes);
    let (input_amax, input_amax_hint) = flush_amax(&mut circuit, input_max, input_hint);
    let (weight_amax, weight_amax_hint) = flush_amax(&mut circuit, weight_max, weight_hint);
    // Public ORIGINAL BF16 dy, not its E5M2 quantization (.25 maximum).
    let seed_hint = layer::fixed_seed_bf16()
        .into_iter()
        .map(|word| word & 0x7fff)
        .max()
        .unwrap();
    let seed_hint = if seed_hint < 0x0080 { 0 } else { seed_hint };
    let seed_amax = circuit.linear(vec![(0, B::from(u32::from(seed_hint)))]);
    let maxima = [input_amax, weight_amax, seed_amax];
    let mut overwrite_histories = Vec::with_capacity(HISTORY_WORDS);
    for (index, &raw) in w.overwrite_histories.iter().enumerate() {
        let wire = circuit.alloc(B::from(raw));
        let mut equation = vec![(wire, B::one())];
        if index % layer::HISTORY == 0 {
            equation.push((maxima[index / layer::HISTORY], -B::from(1u32 << 16)));
        }
        circuit.assert_zero(equation);
        overwrite_histories.push(wire);
    }
    let groups = ROLES
        .into_iter()
        .zip([
            input_wires,
            weight_wires,
            compute_scales,
            compute_histories,
            overwrite_scales,
            overwrite_histories,
        ])
        .map(|(role, wires)| (layer::role_spec(role).name.to_owned(), wires))
        .collect::<Vec<_>>();
    circuit.check().map_err(|_| Error::Circuit)?;
    preflight(&circuit, &groups)?;
    Ok(Compiled {
        circuit,
        groups,
        amax_bf16: [input_amax_hint, weight_amax_hint, seed_hint],
    })
}
pub fn approved() -> Result<(Program, Vec<(String, Vec<Wire>)>), Error> {
    let input = [0; INPUT_WORDS];
    let weights = [0; WEIGHT_WORDS];
    let scales = [UNIT_BF16; SCALE_WORDS];
    let histories = [0; HISTORY_WORDS];
    let overwrite_scales = [UNIT_FP32; SCALE_WORDS];
    let mut overwrite_histories = [0; HISTORY_WORDS];
    let seed = layer::fixed_seed_bf16()
        .into_iter()
        .map(|word| word & 0x7fff)
        .max()
        .unwrap();
    overwrite_histories[2 * layer::HISTORY] = u32::from(seed) << 16;
    let compiled = compile(&Witness {
        input: &input,
        weights_bf16_expanded: &weights,
        compute_scales: &scales,
        compute_histories: &histories,
        overwrite_scales: &overwrite_scales,
        overwrite_histories: &overwrite_histories,
    })?;
    Ok((compiled.circuit.program, compiled.groups))
}
pub fn expected_roots(st: &layer::Statement) -> Result<[Root; 6], Error> {
    layer::validate_statement(st).map_err(|_| Error::Statement)?;
    Ok(std::array::from_fn(|index| {
        st.boundaries[ROLES[index] as usize].root.clone()
    }))
}
pub fn context(st: &layer::Statement) -> Result<Vec<u8>, Error> {
    let envelope = layer::stage_context(st, layer::Stage::QuantizationStateOverwrite)
        .map_err(|_| Error::Statement)?;
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-PRIVATE-FRESH-FP8-METADATA-BF16-AMAX-FTZ-v1\0");
    hash.update(envelope);
    for word in layer::fixed_seed_bf16() {
        hash.update(word.to_le_bytes());
    }
    Ok(hash.finalize().to_vec())
}
pub fn verify(st: &layer::Statement, proof: &Proof) -> Result<(), Error> {
    let context = context(st)?;
    let roots = expected_roots(st)?;
    let (program, groups) = approved()?;
    argument::verify(&program, &groups, &roots, &context, proof).map_err(|_| Error::Proof)
}
