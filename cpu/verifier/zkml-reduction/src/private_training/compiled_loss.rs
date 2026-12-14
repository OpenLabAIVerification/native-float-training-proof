//! Exact four-lane FP32 synthetic loss of the pinned compiled CPU component.
//!
//! This is NOT next-token cross entropy and NOT an unrounded field reduction.
//! Every one of the128 FMAs and three final adds has its own proved FP32 RNE
//! boundary. BF16 Y is finite, |Y|<=64 and lies on the2^-18 grid. The public
//! seed is n/64, so exact candidates are signed integers in units2^-24.
//! All candidates are bounded by2048 (with margin for rounding); nonzero values
//! are normal in FP32, making FTZ irrelevant. Exact zero is positive by the
//! RNE/+0-initialized lane induction, including negative-zero BF16 inputs.
//!
//! Integer interval checks use units2^-49 and61-bit slacks. All comparison
//! sums stay below2^62, below the Goldilocks modulus. This preserves the native
//! schedule under the pinned primitive assumptions, not a binary-refinement,
//! GPU-equivalence or whole-layer security theorem.
use super::{argument, arithmetic::Circuit, compiled_layer as layer, step_layout};
use crate::adamw_native_private_pcs::Root;
use crate::adamw_ssa::{Program, Wire};
use crate::goldilocks::Goldilocks as B;
use ark_ff::One;
use sha2::{Digest, Sha256};

pub const OUTPUT_WORDS: usize = layer::M * layer::N;
pub const ROUNDING_STEPS: usize = OUTPUT_WORDS + 3;
const MAX_CANDIDATE: u64 = 1 << 35; //2048 in units2^-24.
const MAX_Y_GRID: u64 = 1 << 24; //64 in units2^-18.
pub const ROLES: [layer::Role; 2] = [layer::Role::OutputBf16, layer::Role::LossFp32];
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<Wire>)>,
    pub loss: u32,
    /// Private rounded FP32 words in exact FMA/add execution order.
    pub trace: Vec<u32>,
}
pub type Proof = argument::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Circuit,
    Statement,
    Proof,
}

fn product(c: &mut Circuit, a: Wire, b: Wire) -> Wire {
    let out = c.alloc(c.witness[a] * c.witness[b]);
    c.assert_product(
        vec![(a, B::one())],
        vec![(b, B::one())],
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
    debug_assert!((1..=61).contains(&bits));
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
fn signed_coefficient(n: i64) -> B {
    if n < 0 {
        -B::from(n.unsigned_abs())
    } else {
        B::from(n as u64)
    }
}
pub fn seed_numerators() -> [i8; OUTPUT_WORDS] {
    std::array::from_fn(|i| ((i * 11) % 31) as i8 - 15)
}

// Hints deliberately floor unsupported non-grid inputs and clamp unsupported
// exponents to zero; only the fixed equations below decide validity.
fn y_grid_hint(raw: u16) -> i64 {
    let exponent = (raw >> 7) & 255;
    let magnitude = if (109..=133).contains(&exponent) {
        ((128 + u64::from(raw & 127)) << (exponent - 109)) >> 7
    } else {
        0
    };
    if raw & 0x8000 == 0 {
        magnitude as i64
    } else {
        -(magnitude as i64)
    }
}
fn decode_y(c: &mut Circuit, raw_wire: Wire, raw: u16) -> Wire {
    let sign = boolean(c, raw & 0x8000 != 0);
    let zero = boolean(c, raw & 0x7fff == 0);
    let exponent_hint = (raw >> 7) & 255;
    let selectors = (109u16..=133)
        .map(|e| boolean(c, exponent_hint == e))
        .collect::<Vec<_>>();
    let mut one_hot = vec![(zero, B::one()), (0, -B::one())];
    one_hot.extend(selectors.iter().map(|&wire| (wire, B::one())));
    c.assert_zero(one_hot);
    let bits = std::array::from_fn::<_, 7, _>(|i| boolean(c, (raw >> i) & 1 != 0));
    let fraction = c.linear(
        bits.iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    c.assert_product(vec![(zero, B::one())], vec![(fraction, B::one())], vec![]);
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
    c.assert_zero(vec![
        (raw_wire, B::one()),
        (sign, -B::from(32768u64)),
        (exponent, -B::from(128u64)),
        (fraction, -B::one()),
    ]);
    let magnitude = range(c, y_grid_hint(raw).unsigned_abs(), 25);
    let slack = range(
        c,
        MAX_Y_GRID.wrapping_sub(y_grid_hint(raw).unsigned_abs()),
        25,
    );
    c.assert_zero(vec![
        (magnitude, B::one()),
        (slack, B::one()),
        (0, -B::from(MAX_Y_GRID)),
    ]);
    c.assert_product(vec![(zero, B::one())], vec![(magnitude, B::one())], vec![]);
    let scale = c.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    let mantissa = c.linear(vec![(0, B::from(128u64)), (fraction, B::one())]);
    //128*T=(128+fraction)*2^(E-109). T is an integer range word, so this
    //also proves grid membership for low exponents, without truncating Y.
    c.assert_product(
        vec![(mantissa, B::one())],
        vec![(scale, B::one())],
        vec![(magnitude, B::from(128u64))],
    );
    let negative = product(c, sign, magnitude);
    c.linear(vec![(magnitude, B::one()), (negative, -B::from(2u64))])
}

/// Integer-only RNE hint for bounded S*2^-24. Returns (raw FP32, rounded grid
/// integer). Unsupported candidates get a harmless zero hint; the actual
/// magnitude-bound gates still reject them. This never authorizes a value.
pub fn round_hint(sum: i64) -> (u32, i64) {
    if sum.unsigned_abs() > MAX_CANDIDATE {
        return (0, 0);
    }
    if sum == 0 {
        return (0, 0);
    }
    let magnitude = sum.unsigned_abs();
    let leading = 63 - magnitude.leading_zeros();
    let mut exponent = leading + 103;
    let (mut mantissa, rounded) = if leading <= 23 {
        (magnitude << (23 - leading), magnitude)
    } else {
        let shift = leading - 23;
        let retained = magnitude >> shift;
        let remainder = magnitude & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let rounded =
            retained + u64::from(remainder > half || (remainder == half && retained & 1 != 0));
        (rounded, rounded << shift)
    };
    if mantissa == 1 << 24 {
        mantissa = 1 << 23;
        exponent += 1;
    }
    let raw =
        (u32::from(sum < 0) << 31) | ((exponent as u32) << 23) | ((mantissa as u32) - (1 << 23));
    (
        raw,
        if sum < 0 {
            -(rounded as i64)
        } else {
            rounded as i64
        },
    )
}
fn q_hint(raw: u32) -> i64 {
    let exponent = (raw >> 23) & 255;
    let mantissa = (1u64 << 23) | u64::from(raw & 0x7f_ffff);
    let magnitude = if !(103..=138).contains(&exponent) {
        0
    } else if exponent >= 126 {
        mantissa << (exponent - 126)
    } else {
        mantissa >> (126 - exponent)
    };
    if raw >> 31 == 0 {
        magnitude as i64
    } else {
        -(magnitude as i64)
    }
}
struct Rounded {
    raw: Wire,
    q: Wire,
    hint: i64,
}
fn rounding(c: &mut Circuit, exact: Wire, sum: i64, claim: u32) -> Rounded {
    let sign = boolean(c, claim >> 31 != 0);
    let magnitude = range(c, sum.unsigned_abs(), 36);
    let bound = range(c, MAX_CANDIDATE.wrapping_sub(sum.unsigned_abs()), 36);
    c.assert_zero(vec![
        (magnitude, B::one()),
        (bound, B::one()),
        (0, -B::from(MAX_CANDIDATE)),
    ]);
    let neg = product(c, sign, magnitude);
    c.assert_zero(vec![
        (exact, B::one()),
        (magnitude, -B::one()),
        (neg, B::from(2u64)),
    ]);
    let zero = boolean(c, claim == 0);
    let exponent_hint = (claim >> 23) & 255;
    let selectors = (103u32..=138)
        .map(|e| boolean(c, exponent_hint == e))
        .collect::<Vec<_>>();
    let mut one_hot = vec![(zero, B::one()), (0, -B::one())];
    one_hot.extend(selectors.iter().map(|&wire| (wire, B::one())));
    c.assert_zero(one_hot);
    let bits = std::array::from_fn::<_, 23, _>(|i| boolean(c, (claim >> i) & 1 != 0));
    let fraction = c.linear(
        bits.iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    for wire in [magnitude, sign, fraction] {
        c.assert_product(vec![(zero, B::one())], vec![(wire, B::one())], vec![]);
    }
    c.assert_product(
        vec![(selectors[35], B::one())],
        vec![(fraction, B::one())],
        vec![],
    );
    let exponent = c.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from((i + 103) as u64)))
            .collect(),
    );
    let raw = c.alloc(B::from(claim));
    c.assert_zero(vec![
        (raw, B::one()),
        (sign, -B::from(1u64 << 31)),
        (exponent, -B::from(1u64 << 23)),
        (fraction, -B::one()),
    ]);
    let mut fraction_zero = 0;
    for &bit in &bits {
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
    let scale = selected(c, 2);
    let half = selected(c, 1);
    let quarter = selected(c, 0);
    let mantissa = c.linear(vec![(0, B::from(1u64 << 23)), (fraction, B::one())]);
    let center = product(c, mantissa, scale);
    let correction = product(c, fraction_zero, quarter);
    let lower = c.linear(vec![
        (center, B::one()),
        (half, -B::one()),
        (correction, B::one()),
        (bits[0], B::one()),
    ]);
    let upper = c.linear(vec![
        (center, B::one()),
        (half, B::one()),
        (bits[0], -B::one()),
    ]);
    let x = c.linear(vec![(magnitude, B::from(1u64 << 25))]);
    let hint = q_hint(claim);
    let qmag = range(c, hint.unsigned_abs(), 36);
    c.assert_zero(vec![(center, B::one()), (qmag, -B::from(1u64 << 25))]);
    let qneg = product(c, sign, qmag);
    let q = c.linear(vec![(qmag, B::one()), (qneg, -B::from(2u64))]);
    let (scale_hint, half_hint, quarter_hint) = if (103..=138).contains(&exponent_hint) {
        let shift = exponent_hint - 103;
        (1u64 << (shift + 2), 1u64 << (shift + 1), 1u64 << shift)
    } else {
        (0, 0, 0)
    };
    let f = u64::from(claim & 0x7f_ffff);
    let center_hint = ((1u64 << 23) + f) * scale_hint;
    let lower_hint = center_hint
        .wrapping_sub(half_hint)
        .wrapping_add(if f == 0 { quarter_hint } else { 0 })
        .wrapping_add(f & 1);
    let upper_hint = center_hint.wrapping_add(half_hint).wrapping_sub(f & 1);
    let x_hint = sum.unsigned_abs() << 25;
    let lo = range(c, x_hint.wrapping_sub(lower_hint), 61);
    let hi = range(c, upper_hint.wrapping_sub(x_hint), 61);
    c.assert_zero(vec![(x, B::one()), (lower, -B::one()), (lo, -B::one())]);
    c.assert_zero(vec![(upper, B::one()), (x, -B::one()), (hi, -B::one())]);
    Rounded { raw, q, hint }
}

fn loss_hint(output: &[u16]) -> u32 {
    let ns = seed_numerators();
    let mut lanes = [0i64; 4];
    for group in [0, 4] {
        for column in 0..16 {
            for lane in 0..4 {
                let i = (group + lane) * 16 + column;
                lanes[lane] = round_hint(lanes[lane] + y_grid_hint(output[i]) * i64::from(ns[i])).1;
            }
        }
    }
    let left = round_hint(lanes[0] + lanes[1]).1;
    let right = round_hint(lanes[2] + lanes[3]).1;
    round_hint(left + right).0
}
fn preflight(circuit: &Circuit, groups: &[(String, Vec<Wire>)]) -> Result<(), Error> {
    for chunk in argument::program_chunks(&circuit.program).map_err(|_| Error::Circuit)? {
        let n = crate::adamw_ssa_gkr::trace_variables(&chunk).map_err(|_| Error::Circuit)?;
        if 1usize
            .checked_shl((n + 3) as u32)
            .is_none_or(|v| v > 1usize << crate::adamw_wire_logup::MAX_VARIABLES)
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
pub fn compile(output: &[u16]) -> Result<Compiled, Error> {
    if output.len() != OUTPUT_WORDS {
        return Err(Error::Shape);
    }
    compile_claim(output, loss_hint(output))
}
/// The final claim is only a private witness hint, never a numerical rule.
pub fn compile_claim(output: &[u16], claimed_loss: u32) -> Result<Compiled, Error> {
    if output.len() != OUTPUT_WORDS {
        return Err(Error::Shape);
    }
    let mut circuit = Circuit::new();
    let y = output
        .iter()
        .map(|&raw| circuit.alloc(B::from(raw as u64)))
        .collect::<Vec<_>>();
    let decoded = output
        .iter()
        .zip(&y)
        .map(|(&raw, &wire)| decode_y(&mut circuit, wire, raw))
        .collect::<Vec<_>>();
    circuit.check().map_err(|_| Error::Circuit)?;
    let ns = seed_numerators();
    let mut lanes = [1usize; 4];
    let mut hints = [0i64; 4];
    let mut trace = Vec::with_capacity(ROUNDING_STEPS);
    for group in [0, 4] {
        for column in 0..16 {
            for lane in 0..4 {
                let i = (group + lane) * 16 + column;
                let exact = circuit.linear(vec![
                    (lanes[lane], B::one()),
                    (decoded[i], signed_coefficient(i64::from(ns[i]))),
                ]);
                let sum = hints[lane] + y_grid_hint(output[i]) * i64::from(ns[i]);
                let raw = round_hint(sum).0;
                let rounded = rounding(&mut circuit, exact, sum, raw);
                lanes[lane] = rounded.q;
                hints[lane] = rounded.hint;
                trace.push(raw);
            }
        }
    }
    let left_sum = hints[0] + hints[1];
    let left_exact = circuit.linear(vec![(lanes[0], B::one()), (lanes[1], B::one())]);
    let left_raw = round_hint(left_sum).0;
    let left = rounding(&mut circuit, left_exact, left_sum, left_raw);
    trace.push(left_raw);
    let right_sum = hints[2] + hints[3];
    let right_exact = circuit.linear(vec![(lanes[2], B::one()), (lanes[3], B::one())]);
    let right_raw = round_hint(right_sum).0;
    let right = rounding(&mut circuit, right_exact, right_sum, right_raw);
    trace.push(right_raw);
    let final_sum = left.hint + right.hint;
    let final_exact = circuit.linear(vec![(left.q, B::one()), (right.q, B::one())]);
    let final_round = rounding(&mut circuit, final_exact, final_sum, claimed_loss);
    trace.push(claimed_loss);
    let groups = vec![
        (layer::role_spec(ROLES[0]).name.to_owned(), y),
        (
            layer::role_spec(ROLES[1]).name.to_owned(),
            vec![final_round.raw],
        ),
    ];
    circuit.check().map_err(|_| Error::Circuit)?;
    preflight(&circuit, &groups)?;
    Ok(Compiled {
        circuit,
        groups,
        loss: claimed_loss,
        trace,
    })
}
pub fn approved() -> Result<(Program, Vec<(String, Vec<Wire>)>), Error> {
    let c = compile(&[0; OUTPUT_WORDS])?;
    Ok((c.circuit.program, c.groups))
}
pub fn expected_roots(st: &layer::Statement) -> Result<[Root; 2], Error> {
    layer::validate_statement(st).map_err(|_| Error::Statement)?;
    Ok([
        layer::root(st, ROLES[0])
            .map_err(|_| Error::Statement)?
            .clone(),
        layer::root(st, ROLES[1])
            .map_err(|_| Error::Statement)?
            .clone(),
    ])
}
pub fn context(st: &layer::Statement) -> Result<Vec<u8>, Error> {
    let envelope =
        layer::stage_context(st, layer::Stage::SyntheticLoss).map_err(|_| Error::Statement)?;
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-PRIVATE-FOUR-FMA-LANE-SYNTHETIC-LOSS-RNE-v1\0");
    hash.update(envelope);
    for n in seed_numerators() {
        hash.update(n.to_le_bytes());
    }
    Ok(hash.finalize().to_vec())
}
pub fn verify(st: &layer::Statement, proof: &Proof) -> Result<(), Error> {
    let context = context(st)?;
    let roots = expected_roots(st)?;
    let (program, groups) = approved()?;
    argument::verify(&program, &groups, &roots, &context, proof).map_err(|_| Error::Proof)
}
