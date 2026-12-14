//! Exact bounded FP8 linear forward for the frozen compiled CPU component.
//!
//! All 128 outputs use all 32 contraction terms. E4M3FN operands decode exactly
//! in units 2^-9; |X|<=4 and |W|<=0.5 imply every product and every partial sum
//! is an exactly representable FP32 multiple of 2^-18, with scaled magnitude
//! at most 2^24. Consequently the field contraction equals the declared FP32
//! dot on this domain: this is an exact-sum lemma, not a numerical tolerance.
//! The final BF16 RNE is enforced by integer rounding intervals, including
//! binade boundaries and ties. Exact cancellation produces positive zero.
//!
//! The native CPU dot's FP32 primitive and positive-zero behavior remain the
//! explicit captured primitive assumptions; this is not binary refinement or
//! GPU equivalence. The existing conditional PCS/LogUp/masking premises apply.
use super::{argument, arithmetic::Circuit, compiled_layer as layer, step_layout};
use crate::adamw_native_private_pcs::Root;
use crate::adamw_ssa::{Program, Wire};
use crate::goldilocks::Goldilocks as B;
use ark_ff::One;
use sha2::{Digest, Sha256};

pub const INPUT_WORDS: usize = layer::M * layer::K;
pub const WEIGHT_WORDS: usize = layer::N * layer::K;
pub const OUTPUT_WORDS: usize = layer::M * layer::N;
const MAX_SUM: u64 = 1 << 24;
const UNIT_SCALE: u16 = 0x3f80;
pub const ROLES: [layer::Role; 4] = [
    layer::Role::InputE4m3fn,
    layer::Role::WeightE4m3fn,
    layer::Role::ComputeScalesBf16,
    layer::Role::OutputBf16,
];
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<Wire>)>,
    /// Private helpers; callers must explicitly declassify development data.
    pub output: Vec<u16>,
    pub integer_sums: Vec<i64>,
}
pub type Proof = argument::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Circuit,
    Statement,
    Proof,
}

fn product(c: &mut Circuit, left: Wire, right: Wire) -> Wire {
    let out = c.alloc(c.witness[left] * c.witness[right]);
    c.assert_product(
        vec![(left, B::one())],
        vec![(right, B::one())],
        vec![(out, B::one())],
    );
    out
}
fn boolean(c: &mut Circuit, value: bool) -> Wire {
    let wire = c.alloc(B::from(u64::from(value)));
    c.assert_product(
        vec![(wire, B::one())],
        vec![(wire, B::one()), (0, -B::one())],
        vec![],
    );
    wire
}
fn complement(c: &mut Circuit, wire: Wire) -> Wire {
    c.linear(vec![(0, B::one()), (wire, -B::one())])
}
fn range(c: &mut Circuit, value: u64, bits: usize) -> Wire {
    debug_assert!((1..=34).contains(&bits));
    let raw = c.alloc(B::from(value));
    let mut terms = vec![(raw, -B::one())];
    for offset in (0..bits).step_by(8) {
        let width = (bits - offset).min(8);
        let byte = c.alloc(B::from((value >> offset) & ((1u64 << width) - 1)));
        c.program.byte_queries.push(byte);
        if width < 8 {
            let shifted = c.linear(vec![(byte, B::from(1u64 << (8 - width)))]);
            c.program.byte_queries.push(shifted);
        }
        terms.push((byte, B::from(1u64 << offset)));
    }
    c.assert_zero(terms);
    raw
}

/// Integer witness helper; code legality/bounds are separately constrained.
pub fn signed_units(code: u8) -> i64 {
    let magnitude = code & 127;
    let exponent = magnitude >> 3;
    let fraction = i64::from(magnitude & 7);
    let units = if exponent == 0 {
        fraction
    } else {
        (8 + fraction) << (exponent - 1)
    };
    if code & 128 == 0 {
        units
    } else {
        -units
    }
}

pub(crate) fn decode(c: &mut Circuit, raw: Wire, code: u8, bound: u8) -> Wire {
    let bits = std::array::from_fn::<_, 8, _>(|i| boolean(c, (code >> i) & 1 != 0));
    let mut linked = vec![(raw, -B::one())];
    linked.extend(
        bits.iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i))),
    );
    c.assert_zero(linked);
    let magnitude = c.linear(
        bits[..7]
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    let slack = c.alloc(B::from(bound.wrapping_sub(code & 127) as u64));
    c.program.byte_queries.push(slack);
    c.assert_zero(vec![
        (magnitude, B::one()),
        (slack, B::one()),
        (0, -B::from(bound as u64)),
    ]);

    // Compute 2^exponent and [exponent==0] directly from its four bits. The
    // exponent-zero branch restores the standard FP8 subnormal formula.
    let mut power = 0; // canonical one wire
    let mut exponent_zero = 0;
    for (i, &bit) in bits[3..7].iter().enumerate() {
        let factor = c.linear(vec![
            (0, B::one()),
            (bit, B::from((1u64 << (1usize << i)) - 1)),
        ]);
        power = product(c, power, factor);
        let not_bit = complement(c, bit);
        exponent_zero = product(c, exponent_zero, not_bit);
    }
    let fraction = c.linear(
        bits[..3]
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    let mantissa = c.linear(vec![
        (fraction, B::one()),
        (0, B::from(8u64)),
        (exponent_zero, -B::from(8u64)),
    ]);
    let doubled_factor = c.linear(vec![(power, B::one()), (exponent_zero, B::one())]);
    let units = c.alloc(B::from(signed_units(code).unsigned_abs()));
    // 2*units=(fraction+8*[exp!=0])*(2^exp+[exp==0]). All terms are
    // bounded integers; the same equation handles normals and subnormals.
    c.assert_product(
        vec![(mantissa, B::one())],
        vec![(doubled_factor, B::one())],
        vec![(units, B::from(2u64))],
    );
    let negative = product(c, bits[7], units);
    c.linear(vec![(units, B::one()), (negative, -B::from(2u64))])
}

fn sums(input: &[u8], weights: &[u8]) -> Vec<i64> {
    (0..OUTPUT_WORDS)
        .map(|index| {
            let (row, column) = (index / layer::N, index % layer::N);
            (0..layer::K)
                .map(|k| {
                    signed_units(input[row * layer::K + k])
                        * signed_units(weights[column * layer::K + k])
                })
                .sum()
        })
        .collect()
}
/// Integer-only BF16 RNE hint for S*2^-18. No FP host arithmetic is used.
pub fn bf16_hint(sum: i64) -> u16 {
    if sum == 0 {
        return 0;
    }
    let magnitude = sum.unsigned_abs();
    let leading = 63 - magnitude.leading_zeros();
    let mut exponent = leading + 109;
    let mut significand = if leading <= 7 {
        magnitude << (7 - leading)
    } else {
        let shift = leading - 7;
        let retained = magnitude >> shift;
        let remainder = magnitude & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        retained + u64::from(remainder > half || (remainder == half && retained & 1 != 0))
    };
    if significand == 256 {
        significand = 128;
        exponent += 1;
    }
    (u16::from(sum < 0) << 15) | ((exponent as u16) << 7) | (significand as u16 - 128)
}

pub(crate) fn output_interval(c: &mut Circuit, sum_wire: Wire, sum: i64, claim: u16) -> Wire {
    let sign = boolean(c, claim & 0x8000 != 0);
    let magnitude_value = sum.unsigned_abs();
    let magnitude = range(c, magnitude_value, 25);
    let bound_slack = range(c, MAX_SUM.wrapping_sub(magnitude_value), 25);
    c.assert_zero(vec![
        (magnitude, B::one()),
        (bound_slack, B::one()),
        (0, -B::from(MAX_SUM)),
    ]);
    let negative = product(c, sign, magnitude);
    c.assert_zero(vec![
        (sum_wire, B::one()),
        (magnitude, -B::one()),
        (negative, B::from(2u64)),
    ]);

    let zero = boolean(c, claim == 0);
    let exponent_hint = (claim >> 7) & 255;
    let selectors = (109u16..=133)
        .map(|e| boolean(c, exponent_hint == e))
        .collect::<Vec<_>>();
    let mut one_hot = vec![(zero, B::one()), (0, -B::one())];
    one_hot.extend(selectors.iter().map(|&wire| (wire, B::one())));
    c.assert_zero(one_hot);
    let fraction_bits = std::array::from_fn::<_, 7, _>(|i| boolean(c, (claim >> i) & 1 != 0));
    let fraction = c.linear(
        fraction_bits
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    for wire in [magnitude, sign, fraction] {
        c.assert_product(vec![(zero, B::one())], vec![(wire, B::one())], vec![]);
    }
    c.assert_product(
        vec![(selectors[24], B::one())],
        vec![(fraction, B::one())],
        vec![],
    );
    let exponent = c.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from((i + 109) as u64)))
            .collect(),
    );
    let raw = c.alloc(B::from(claim as u64));
    c.assert_zero(vec![
        (raw, B::one()),
        (sign, -B::from(32768u64)),
        (exponent, -B::from(128u64)),
        (fraction, -B::one()),
    ]);

    let mut fraction_zero = 0;
    for &bit in &fraction_bits {
        let not_bit = complement(c, bit);
        fraction_zero = product(c, fraction_zero, not_bit);
    }
    let selected = |c: &mut Circuit, base: usize| {
        c.linear(
            selectors
                .iter()
                .enumerate()
                .map(|(i, &wire)| (wire, B::from(1u64 << (i + base))))
                .collect(),
        )
    };
    // In 2^-27 units: center=(128+f)*2^(E-107), half=2^(E-108),
    // quarter=2^(E-109). At a binade start the lower half-gap is a quarter.
    let scale = selected(c, 2);
    let half = selected(c, 1);
    let quarter = selected(c, 0);
    let mantissa = c.linear(vec![(0, B::from(128u64)), (fraction, B::one())]);
    let center = product(c, mantissa, scale);
    let binade_correction = product(c, fraction_zero, quarter);
    let lower = c.linear(vec![
        (center, B::one()),
        (half, -B::one()),
        (binade_correction, B::one()),
        (fraction_bits[0], B::one()),
    ]);
    let upper = c.linear(vec![
        (center, B::one()),
        (half, B::one()),
        (fraction_bits[0], -B::one()),
    ]);
    let scaled_magnitude = c.linear(vec![(magnitude, B::from(512u64))]);

    // Invalid exponent hints select zero factors and therefore unsatisfied
    // fixed gates; no untrusted exponent is ever used in a shift operation.
    let (scale_hint, half_hint, quarter_hint) = if (109..=133).contains(&exponent_hint) {
        let shift = u32::from(exponent_hint - 109);
        (1u64 << (shift + 2), 1u64 << (shift + 1), 1u64 << shift)
    } else {
        (0, 0, 0)
    };
    let f = u64::from(claim & 127);
    let center_hint = (128 + f) * scale_hint;
    let lower_hint = center_hint
        .wrapping_sub(half_hint)
        .wrapping_add(if f == 0 { quarter_hint } else { 0 })
        .wrapping_add(f & 1);
    let upper_hint = center_hint.wrapping_add(half_hint).wrapping_sub(f & 1);
    let x = magnitude_value << 9;
    let lower_slack = range(c, x.wrapping_sub(lower_hint), 34);
    let upper_slack = range(c, upper_hint.wrapping_sub(x), 34);
    // Every valid interval endpoint is <2^34 and the added slacks are <2^34;
    // these comparisons cannot wrap the Goldilocks modulus. The active lower
    // endpoint is >=511, so the interval itself proves magnitude!=0 whenever
    // the zero branch is not selected. Zero forces all interval terms/slacks0.
    c.assert_zero(vec![
        (scaled_magnitude, B::one()),
        (lower, -B::one()),
        (lower_slack, -B::one()),
    ]);
    c.assert_zero(vec![
        (upper, B::one()),
        (scaled_magnitude, -B::one()),
        (upper_slack, -B::one()),
    ]);
    raw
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

pub fn compile(input: &[u8], weights: &[u8], scales: &[u16]) -> Result<Compiled, Error> {
    if input.len() != INPUT_WORDS || weights.len() != WEIGHT_WORDS || scales.len() != 3 {
        return Err(Error::Shape);
    }
    let output = sums(input, weights)
        .into_iter()
        .map(bf16_hint)
        .collect::<Vec<_>>();
    compile_claim(input, weights, scales, &output)
}
/// Claims are witness hints only. This builds the SAME approved equations for
/// coherent incorrect BF16 outputs, which must fail actual interval gates.
pub fn compile_claim(
    input: &[u8],
    weights: &[u8],
    scales: &[u16],
    claimed_output: &[u16],
) -> Result<Compiled, Error> {
    if input.len() != INPUT_WORDS
        || weights.len() != WEIGHT_WORDS
        || scales.len() != 3
        || claimed_output.len() != OUTPUT_WORDS
    {
        return Err(Error::Shape);
    }
    let mut circuit = Circuit::new();
    let input_wires = input
        .iter()
        .map(|&v| circuit.alloc(B::from(v as u64)))
        .collect::<Vec<_>>();
    let weight_wires = weights
        .iter()
        .map(|&v| circuit.alloc(B::from(v as u64)))
        .collect::<Vec<_>>();
    let scale_wires = scales
        .iter()
        .map(|&v| circuit.alloc(B::from(v as u64)))
        .collect::<Vec<_>>();
    for &wire in &scale_wires {
        circuit.assert_zero(vec![(wire, B::one()), (0, -B::from(UNIT_SCALE as u64))]);
    }
    let decoded_input = input
        .iter()
        .zip(&input_wires)
        .map(|(&code, &wire)| decode(&mut circuit, wire, code, 0x48))
        .collect::<Vec<_>>();
    let decoded_weight = weights
        .iter()
        .zip(&weight_wires)
        .map(|(&code, &wire)| decode(&mut circuit, wire, code, 0x30))
        .collect::<Vec<_>>();
    circuit.check().map_err(|_| Error::Circuit)?;
    let integer_sums = sums(input, weights);
    let mut output_wires = Vec::with_capacity(OUTPUT_WORDS);
    for index in 0..OUTPUT_WORDS {
        let (row, column) = (index / layer::N, index % layer::N);
        let products = (0..layer::K)
            .map(|k| {
                product(
                    &mut circuit,
                    decoded_input[row * layer::K + k],
                    decoded_weight[column * layer::K + k],
                )
            })
            .collect::<Vec<_>>();
        let sum_wire = circuit.linear(products.into_iter().map(|wire| (wire, B::one())).collect());
        output_wires.push(output_interval(
            &mut circuit,
            sum_wire,
            integer_sums[index],
            claimed_output[index],
        ));
    }
    let groups = [input_wires, weight_wires, scale_wires, output_wires]
        .into_iter()
        .zip(ROLES)
        .map(|(wires, role)| (layer::role_spec(role).name.to_owned(), wires))
        .collect::<Vec<_>>();
    circuit.check().map_err(|_| Error::Circuit)?;
    preflight(&circuit, &groups)?;
    Ok(Compiled {
        circuit,
        groups,
        output: claimed_output.to_vec(),
        integer_sums,
    })
}
pub fn approved() -> Result<(Program, Vec<(String, Vec<Wire>)>), Error> {
    let compiled = compile(&[0; INPUT_WORDS], &[0; WEIGHT_WORDS], &[UNIT_SCALE; 3])?;
    Ok((compiled.circuit.program, compiled.groups))
}
pub fn expected_roots(st: &layer::Statement) -> Result<[Root; 4], Error> {
    layer::validate_statement(st).map_err(|_| Error::Statement)?;
    Ok([
        layer::root(st, ROLES[0])
            .map_err(|_| Error::Statement)?
            .clone(),
        layer::root(st, ROLES[1])
            .map_err(|_| Error::Statement)?
            .clone(),
        layer::root(st, ROLES[2])
            .map_err(|_| Error::Statement)?
            .clone(),
        layer::root(st, ROLES[3])
            .map_err(|_| Error::Statement)?
            .clone(),
    ])
}
pub fn context(st: &layer::Statement) -> Result<Vec<u8>, Error> {
    let envelope =
        layer::stage_context(st, layer::Stage::ForwardDot).map_err(|_| Error::Statement)?;
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-PRIVATE-EXACT-E4M3FN-DOT-GRID2^-18-BF16-RNE-v1\0");
    hash.update(envelope);
    Ok(hash.finalize().to_vec())
}
pub fn verify(st: &layer::Statement, proof: &Proof) -> Result<(), Error> {
    let context = context(st)?;
    let roots = expected_roots(st)?;
    let (program, groups) = approved()?;
    argument::verify(&program, &groups, &roots, &context, proof).map_err(|_| Error::Proof)
}
