//! Ordered FP32 gradient norm for the frozen fresh-state CPU component.
//!
//! Gradients are exact FP32 expansions of BF16 values on the2^-15 grid,
//! |g|<=8. Each square is exactly FP32-representable (at most16 significant
//! bits). Every one of512 FMA accumulations and three final additions still
//! has its own proved RNE boundary. Integer carriers use units2^-30.
//!
//! Monotonic RNE bounds each lane by the all-|g|=8 path:128*64=8192;
//! final pairs are<=16384 and the sum<=32768, or integer2^45. Nonzero sums
//! are normal FP32, so the selected input/output FTZ rules have no effect.
//! A single existing compact SSA square-root certificate proves the norm.
//! This is the norm subproof only, not clipping, AdamW or full-layer ZK.

use super::{argument, arithmetic::Circuit, compiled_layer as layer, step_layout};
use crate::adamw_native_private_pcs::Root;
use crate::adamw_ssa::{self as ssa, Program, Wire, WordWires};
use crate::goldilocks::Goldilocks as B;
use ark_ff::One;
use sha2::{Digest, Sha256};

pub const WORDS: usize = layer::N * layer::K;
pub const ROUNDING_STEPS: usize = WORDS + 3;
const MAX_GRADIENT_UNITS: u64 = 1 << 18;
const MAX_SUM: u64 = 1 << 45;
const SMALL_LIMIT: u64 = 1 << 24;
pub const ROLES: [layer::Role; 2] = [
    layer::Role::WeightGradientFp32,
    layer::Role::GradientNormFp32,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Circuit,
    Statement,
    Proof,
}
pub type Proof = argument::Proof;
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<Wire>)>,
    /// Private witness helpers, not public receipt fields by default.
    pub norm: u32,
    pub sum_square: u32,
    pub trace: Vec<u32>,
}

fn product(c: &mut Circuit, a: Wire, b: Wire) -> Wire {
    let wire = c.alloc(c.witness[a] * c.witness[b]);
    c.assert_product(
        vec![(a, B::one())],
        vec![(b, B::one())],
        vec![(wire, B::one())],
    );
    wire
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
fn complement(c: &mut Circuit, bit: Wire) -> Wire {
    c.linear(vec![(0, B::one()), (bit, -B::one())])
}
fn range(c: &mut Circuit, value: u64, bits: usize) -> Wire {
    debug_assert!((1..=46).contains(&bits));
    let wire = c.alloc(B::from(value));
    let mut terms = vec![(wire, -B::one())];
    for offset in (0..bits).step_by(8) {
        let width = (bits - offset).min(8);
        let byte = c.alloc(B::from((value >> offset) & ((1u64 << width) - 1)));
        c.program.byte_queries.push(byte);
        if width < 8 {
            let scaled = c.linear(vec![(byte, B::from(1u64 << (8 - width)))]);
            c.program.byte_queries.push(scaled);
        }
        terms.push((byte, B::from(1u64 << offset)));
    }
    c.assert_zero(terms);
    wire
}

fn gradient_hint(raw: u32) -> u64 {
    let bf16 = raw >> 16;
    let exponent = (bf16 >> 7) & 255;
    if !(112..=130).contains(&exponent) {
        return 0;
    }
    ((128 + u64::from(bf16 & 127)) << (exponent - 112)) >> 7
}

/// Constrain a raw FP32 word to an exact BF16 expansion and its2^-15 grid.
/// Hint truncation is checked by128*T=M*2^(E-112), not accepted as a cast.
fn gradient_magnitude(c: &mut Circuit, raw_wire: Wire, raw: u32) -> Wire {
    let bf16 = raw >> 16;
    let sign = boolean(c, raw >> 31 != 0);
    let zero = boolean(c, raw & 0x7fff_ffff == 0);
    let exponent_hint = (bf16 >> 7) & 255;
    let selectors = (112u32..=130)
        .map(|e| boolean(c, exponent_hint == e))
        .collect::<Vec<_>>();
    let mut one_hot = vec![(zero, B::one()), (0, -B::one())];
    one_hot.extend(selectors.iter().map(|&wire| (wire, B::one())));
    c.assert_zero(one_hot);
    let fraction_bits = std::array::from_fn::<_, 7, _>(|i| boolean(c, (bf16 >> i) & 1 != 0));
    let fraction = c.linear(
        fraction_bits
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    c.assert_product(vec![(zero, B::one())], vec![(fraction, B::one())], vec![]);
    c.assert_product(
        vec![(selectors[18], B::one())],
        vec![(fraction, B::one())],
        vec![],
    );
    let exponent = c.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from((i + 112) as u64)))
            .collect(),
    );
    c.assert_zero(vec![
        (raw_wire, B::one()),
        (sign, -B::from(1u64 << 31)),
        (exponent, -B::from(1u64 << 23)),
        (fraction, -B::from(1u64 << 16)),
    ]);
    let t = range(c, gradient_hint(raw), 19);
    let slack = range(c, MAX_GRADIENT_UNITS.wrapping_sub(gradient_hint(raw)), 19);
    c.assert_zero(vec![
        (t, B::one()),
        (slack, B::one()),
        (0, -B::from(MAX_GRADIENT_UNITS)),
    ]);
    c.assert_product(vec![(zero, B::one())], vec![(t, B::one())], vec![]);
    let scale = c.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    let mantissa = c.linear(vec![(0, B::from(128u64)), (fraction, B::one())]);
    c.assert_product(
        vec![(mantissa, B::one())],
        vec![(scale, B::one())],
        vec![(t, B::from(128u64))],
    );
    t
}

/// RNE of nonnegative S*2^-30, represented as raw FP32 plus rounded integer Q.
/// Witness helper only; the independent circuit equations below enforce it.
pub fn integer_rne_hint(sum: u64) -> Result<(u32, u64), Error> {
    if sum > MAX_SUM {
        return Err(Error::Circuit);
    }
    if sum == 0 {
        return Ok((0, 0));
    }
    let leading = 63 - sum.leading_zeros();
    let mut exponent = leading + 97;
    let (mut mantissa, rounded) = if leading <= 23 {
        (sum << (23 - leading), sum)
    } else {
        let shift = leading - 23;
        let retained = sum >> shift;
        let remainder = sum & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let m = retained + u64::from(remainder > half || (remainder == half && retained & 1 != 0));
        (m, m << shift)
    };
    if mantissa == 1 << 24 {
        mantissa = 1 << 23;
        exponent += 1;
    }
    Ok(((exponent << 23) | (mantissa as u32 - (1 << 23)), rounded))
}
fn q_hint(raw: u32) -> u64 {
    let exponent = (raw >> 23) & 255;
    if !(97..=142).contains(&exponent) {
        return 0;
    }
    let mantissa = (1u64 << 23) | u64::from(raw & 0x7f_ffff);
    if exponent >= 120 {
        mantissa << (exponent - 120)
    } else {
        mantissa >> (120 - exponent)
    }
}
struct Rounded {
    raw: Wire,
    q: Wire,
    hint: u64,
}

/// Integer-domain RNE avoids a2^-55 common scale, which would exceed this
/// field. Low exponents are exact on the source grid. High exponents use
/// integer midpoints, with a ceiling at the E121 power-of-two lower edge.
fn rounding(c: &mut Circuit, exact: Wire, sum: u64, claim: u32) -> Rounded {
    let source = range(c, sum, 46);
    let source_bound = range(c, MAX_SUM.wrapping_sub(sum), 46);
    c.assert_zero(vec![
        (source, B::one()),
        (source_bound, B::one()),
        (0, -B::from(MAX_SUM)),
    ]);
    c.assert_zero(vec![(exact, B::one()), (source, -B::one())]);
    let zero = boolean(c, claim == 0);
    let exponent_hint = (claim >> 23) & 255;
    let selectors = (97u32..=142)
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
    for wire in [source, fraction] {
        c.assert_product(vec![(zero, B::one())], vec![(wire, B::one())], vec![]);
    }
    c.assert_product(
        vec![(selectors[45], B::one())],
        vec![(fraction, B::one())],
        vec![],
    );
    let exponent = c.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from((i + 97) as u64)))
            .collect(),
    );
    let raw = c.alloc(B::from(claim));
    c.assert_zero(vec![
        (raw, B::one()),
        (exponent, -B::from(1u64 << 23)),
        (fraction, -B::one()),
    ]);
    let hint = q_hint(claim);
    let q = range(c, hint, 46);
    c.assert_product(vec![(zero, B::one())], vec![(q, B::one())], vec![]);
    let small = c.linear(
        selectors[..24]
            .iter()
            .map(|&wire| (wire, B::one()))
            .collect(),
    );
    let large = c.linear(
        selectors[24..]
            .iter()
            .map(|&wire| (wire, B::one()))
            .collect(),
    );
    let small_slack_hint = if (97..=120).contains(&exponent_hint) {
        SMALL_LIMIT.wrapping_sub(hint)
    } else {
        0
    };
    let small_slack = range(c, small_slack_hint, 24);
    // This guard is load-bearing: without it Q*denominator could reach2^68
    // and a false low-exponent result could exploit field multiplication wrap.
    c.assert_product(
        vec![(small, B::one())],
        vec![
            (q, B::one()),
            (small_slack, B::one()),
            (0, -B::from(SMALL_LIMIT)),
        ],
        vec![],
    );
    let dyadic = c.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(i, &wire)| {
                let e = i + 97;
                (wire, B::from(if e >= 121 { 1u64 << (e - 120) } else { 1 }))
            })
            .collect(),
    );
    let denominator = c.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(i, &wire)| {
                let e = i + 97;
                (wire, B::from(if e < 120 { 1u64 << (120 - e) } else { 1 }))
            })
            .collect(),
    );
    let mantissa = c.linear(vec![(0, B::from(1u64 << 23)), (fraction, B::one())]);
    let numerator = product(c, mantissa, dyadic);
    c.assert_product(
        vec![(q, B::one())],
        vec![(denominator, B::one())],
        vec![(numerator, B::one())],
    );
    let mut fraction_zero = 0;
    for &bit in &bits {
        let not_bit = complement(c, bit);
        fraction_zero = product(c, fraction_zero, not_bit);
    }
    let half = c.linear(
        selectors
            .iter()
            .enumerate()
            .skip(24)
            .map(|(i, &wire)| (wire, B::from(1u64 << (i + 97 - 121))))
            .collect(),
    );
    let quarter = c.linear(
        selectors
            .iter()
            .enumerate()
            .skip(24)
            .map(|(i, &wire)| {
                let e = i + 97;
                (wire, B::from(if e == 121 { 1 } else { 1u64 << (e - 122) }))
            })
            .collect(),
    );
    let correction = product(c, fraction_zero, quarter);
    let odd = product(c, large, bits[0]);
    let lower = c.linear(vec![
        (q, B::one()),
        (half, -B::one()),
        (correction, B::one()),
        (odd, B::one()),
    ]);
    let upper = c.linear(vec![(q, B::one()), (half, B::one()), (odd, -B::one())]);
    let high = (121..=142).contains(&exponent_hint);
    let half_hint = if high {
        1u64 << (exponent_hint - 121)
    } else {
        0
    };
    let quarter_hint = if !high {
        0
    } else if exponent_hint == 121 {
        1
    } else {
        1u64 << (exponent_hint - 122)
    };
    let f = u64::from(claim & 0x7f_ffff);
    let odd_hint = if high { f & 1 } else { 0 };
    let lower_hint = hint
        .wrapping_sub(half_hint)
        .wrapping_add(if f == 0 { quarter_hint } else { 0 })
        .wrapping_add(odd_hint);
    let upper_hint = hint.wrapping_add(half_hint).wrapping_sub(odd_hint);
    let lo = range(c, sum.wrapping_sub(lower_hint), 46);
    let hi = range(c, upper_hint.wrapping_sub(sum), 46);
    c.assert_zero(vec![
        (source, B::one()),
        (lower, -B::one()),
        (lo, -B::one()),
    ]);
    c.assert_zero(vec![
        (upper, B::one()),
        (source, -B::one()),
        (hi, -B::one()),
    ]);
    Rounded { raw, q, hint }
}

fn word(c: &mut Circuit, raw_wire: Wire, raw: u32) -> WordWires {
    let bits = std::array::from_fn::<_, 32, _>(|i| boolean(c, (raw >> i) & 1 != 0));
    let mut equation = vec![(raw_wire, -B::one())];
    equation.extend(
        bits.iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i))),
    );
    c.assert_zero(equation);
    WordWires {
        raw: raw_wire,
        bits,
    }
}

fn preflight(c: &Circuit, groups: &[(String, Vec<Wire>)]) -> Result<(), Error> {
    for chunk in argument::program_chunks(&c.program).map_err(|_| Error::Circuit)? {
        let n = crate::adamw_ssa_gkr::trace_variables(&chunk).map_err(|_| Error::Circuit)?;
        if 1usize
            .checked_shl((n + 3) as u32)
            .is_none_or(|n| n > 1usize << crate::adamw_wire_logup::MAX_VARIABLES)
        {
            return Err(Error::Circuit);
        }
    }
    let all = argument::approved_groups(&c.program, groups).map_err(|_| Error::Circuit)?;
    let ports = step_layout::plan(c.program.wires, &all).map_err(|_| Error::Circuit)?;
    step_layout::port_openings(&ports).map_err(|_| Error::Circuit)?;
    Ok(())
}

pub fn compile(gradients: &[u32]) -> Result<Compiled, Error> {
    compile_inner(gradients, None, None)
}
/// Override the norm word as a witness hint for rejection tests.
pub fn compile_claim(gradients: &[u32], claimed_norm: u32) -> Result<Compiled, Error> {
    compile_inner(gradients, None, Some(claimed_norm))
}
/// Both claims remain witnesses; this does not select another reduction rule.
pub fn compile_sum_claim(
    gradients: &[u32],
    claimed_sum: u32,
    claimed_norm: u32,
) -> Result<Compiled, Error> {
    compile_inner(gradients, Some(claimed_sum), Some(claimed_norm))
}
fn compile_inner(
    gradients: &[u32],
    claimed_sum: Option<u32>,
    claimed_norm: Option<u32>,
) -> Result<Compiled, Error> {
    if gradients.len() != WORDS {
        return Err(Error::Shape);
    }
    let mut c = Circuit::new();
    let gradient_wires = gradients
        .iter()
        .map(|&raw| c.alloc(B::from(raw)))
        .collect::<Vec<_>>();
    let magnitudes = gradients
        .iter()
        .zip(&gradient_wires)
        .map(|(&raw, &wire)| gradient_magnitude(&mut c, wire, raw))
        .collect::<Vec<_>>();
    c.check().map_err(|_| Error::Circuit)?;
    let squares = magnitudes
        .iter()
        .map(|&wire| product(&mut c, wire, wire))
        .collect::<Vec<_>>();
    let mut lanes = [1usize; 4];
    let mut hints = [0u64; 4];
    let mut trace = Vec::with_capacity(ROUNDING_STEPS);
    for base in [0, 4, 8, 12] {
        for column in 0..layer::K {
            for lane in 0..4 {
                let index = (base + lane) * layer::K + column;
                let t = gradient_hint(gradients[index]);
                let sum = hints[lane] + t * t;
                let exact = c.linear(vec![(lanes[lane], B::one()), (squares[index], B::one())]);
                let raw = integer_rne_hint(sum)?.0;
                let rounded = rounding(&mut c, exact, sum, raw);
                lanes[lane] = rounded.q;
                hints[lane] = rounded.hint;
                trace.push(raw);
            }
        }
    }
    let left_sum = hints[0] + hints[1];
    let left_exact = c.linear(vec![(lanes[0], B::one()), (lanes[1], B::one())]);
    let left_raw = integer_rne_hint(left_sum)?.0;
    let left = rounding(&mut c, left_exact, left_sum, left_raw);
    trace.push(left_raw);
    let right_sum = hints[2] + hints[3];
    let right_exact = c.linear(vec![(lanes[2], B::one()), (lanes[3], B::one())]);
    let right_raw = integer_rne_hint(right_sum)?.0;
    let right = rounding(&mut c, right_exact, right_sum, right_raw);
    trace.push(right_raw);
    let final_sum = left.hint + right.hint;
    let final_exact = c.linear(vec![(left.q, B::one()), (right.q, B::one())]);
    let final_raw = claimed_sum.unwrap_or(integer_rne_hint(final_sum)?.0);
    let sum = rounding(&mut c, final_exact, final_sum, final_raw);
    trace.push(final_raw);
    c.check().map_err(|_| Error::Circuit)?;
    let norm = if let Some(claim) = claimed_norm {
        claim
    } else {
        ssa::reference::f32_sqrt(final_raw).map_err(|_| Error::Circuit)?
    };
    let sum_word = word(&mut c, sum.raw, final_raw);
    let norm_wire = c.alloc(B::from(norm));
    let norm_word = word(&mut c, norm_wire, norm);
    let mut native = ssa::Circuit {
        witness: c.witness,
        program: c.program,
        inputs: vec![sum_word.clone()],
        outputs: vec![norm_word.clone()],
    };
    crate::adamw_ssa_sqrt::append_compact_sqrt(&mut native, &sum_word, &norm_word)
        .map_err(|_| Error::Circuit)?;
    let circuit = Circuit {
        witness: native.witness,
        program: native.program,
    };
    circuit.check().map_err(|_| Error::Circuit)?;
    let groups = vec![
        (layer::role_spec(ROLES[0]).name.to_owned(), gradient_wires),
        (layer::role_spec(ROLES[1]).name.to_owned(), vec![norm_wire]),
    ];
    preflight(&circuit, &groups)?;
    Ok(Compiled {
        circuit,
        groups,
        norm,
        sum_square: final_raw,
        trace,
    })
}

pub fn approved() -> Result<(Program, Vec<(String, Vec<Wire>)>), Error> {
    let compiled = compile(&[0; WORDS])?;
    Ok((compiled.circuit.program, compiled.groups))
}
pub fn expected_roots(st: &layer::Statement) -> Result<[Root; 2], Error> {
    layer::validate_statement(st).map_err(|_| Error::Statement)?;
    Ok([
        st.boundaries[ROLES[0] as usize].root.clone(),
        st.boundaries[ROLES[1] as usize].root.clone(),
    ])
}
pub fn context(st: &layer::Statement) -> Result<Vec<u8>, Error> {
    let envelope =
        layer::stage_context(st, layer::Stage::ClippingAndAdamW).map_err(|_| Error::Statement)?;
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-PRIVATE-512-GRADIENT-NORM-FMA-RNE-GRID2^-30-SQRT-v1\0");
    hash.update(envelope);
    Ok(hash.finalize().to_vec())
}
pub fn verify(st: &layer::Statement, proof: &Proof) -> Result<(), Error> {
    let context = context(st)?;
    let roots = expected_roots(st)?;
    let (program, groups) = approved()?;
    argument::verify(&program, &groups, &roots, &context, proof).map_err(|_| Error::Proof)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_round(sum: u64, claim: u32) -> Circuit {
        let mut c = Circuit::new();
        let exact = c.alloc(B::from(sum));
        c.assert_zero(vec![(exact, B::one()), (0, -B::from(sum))]);
        rounding(&mut c, exact, sum, claim);
        c
    }

    #[test]
    fn integer_rounding_matches_native_rne_and_rejects_neighboring_words() {
        let mut sums = vec![0, 1, MAX_SUM, MAX_SUM - 1];
        for leading in 24..45 {
            let shift = leading - 23;
            for m in [
                (1u64 << 23),
                (1u64 << 23) + 1,
                (1u64 << 23) + 2,
                (1u64 << 24) - 2,
                (1u64 << 24) - 1,
            ] {
                let middle = (m << shift) + (1u64 << (shift - 1));
                sums.extend([middle - 1, middle, middle + 1]);
            }
        }
        for sum in sums {
            let expected = ((sum as f64) * 2f64.powi(-30)) as f32;
            let (raw, q) = integer_rne_hint(sum).unwrap();
            assert_eq!(raw, expected.to_bits());
            assert_eq!((q as f64) * 2f64.powi(-30), f64::from(expected));
            check_round(sum, raw).check().unwrap();
            if raw > 0 {
                assert!(check_round(sum, raw - 1).check().is_err());
            }
            assert!(check_round(sum, raw + 1).check().is_err());
        }
    }

    #[test]
    fn low_exponent_product_guard_prevents_modular_aliases() {
        // A coherent field alias exists without the small-arm bound. At E97,
        // fraction all ones gives mantissa2^24-1 and denominator2^23. This
        // positive46-bit Q satisfies Q*denominator=mantissa modulo p, even
        // though it represents a completely different real number. Setting
        // source=Q also satisfies the small-arm interval source=Q. Exercise
        // the actual range frontend and the load-bearing bound separately so
        // this regression does not depend on an already-invalid hint's bytes.
        let modulus = 0xffff_ffff_0000_0001u128;
        let mantissa = (1u64 << 24) - 1;
        let denominator = 1u64 << 23;
        let forged = ((modulus + u128::from(mantissa)) / u128::from(denominator)) as u64;
        assert_eq!(
            u128::from(forged) * u128::from(denominator),
            modulus + u128::from(mantissa)
        );
        assert!(forged > SMALL_LIMIT && forged <= MAX_SUM);
        let mut alias = Circuit::new();
        let q = range(&mut alias, forged, 46);
        alias.assert_product(
            vec![(q, B::one())],
            vec![(0, B::from(denominator))],
            vec![(0, B::from(mantissa))],
        );
        alias.check().unwrap();
        let slack = range(&mut alias, 0, 24);
        alias.assert_zero(vec![
            (q, B::one()),
            (slack, B::one()),
            (0, -B::from(SMALL_LIMIT)),
        ]);
        assert!(alias.check().is_err());
        for sum in [1u64 << 31, 1u64 << 40, MAX_SUM] {
            // Pretend these large positive grid integers are the smallest
            // normal output. The small-arm guard and exact grid relation fail.
            assert!(check_round(sum, 97u32 << 23).check().is_err());
        }
        for claim in [0x8000_0000, 0x7f80_0000, 0x7fc0_0000] {
            assert!(check_round(0, claim).check().is_err());
        }
    }
}
