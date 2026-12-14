//! Standard E4M3FN conversion constraints for raw binary32 encodings.
//!
//! Conversion is round-to-nearest, ties-to-even, with signed zero preserved.
//! This bounded gadget accepts finite magnitudes through448 and rejects larger
//! values; it does not implement saturation. The first CPU master-conversion
//! profile separately proves |master|<=0.5 before BF16 rounding, so saturation
//! cannot occur in that profile. Tiny finite masters are retained as raw FP32
//! words, even when their BF16/FP8 execution copies round to signed zero.
//!
//! The intervals are arithmetic constraints, not an FP8 lookup benchmark. Their
//! integer slack ranges use the existing byte LogUp/GKR frontend. These gadgets
//! are not a proof system: callers must bind their approved program and private
//! boundary commitments using the shared proof/verifier stack.

use super::{B, Builder, Circuit, CircuitError, RangeMode, Wire, WordWires};
use ark_ff::One;
use std::collections::HashMap;

/// Largest finite E4M3FN value,448, as a positive binary32 encoding.
const MAX_RAW: u32 = 0x43e0_0000;
const HALF_RAW: u32 = 0x3f00_0000;

fn builder(circuit: &Circuit) -> Result<Builder, CircuitError> {
    if circuit.witness.first() != Some(&B::one()) {
        return Err(CircuitError::Shape);
    }
    Ok(Builder {
        c: circuit.clone(),
        constants: HashMap::from([(1, 0)]),
        decoded: HashMap::new(),
        range_mode: RangeMode::ByteLookupGkr,
    })
}

/// Positive E4M3FN magnitude in units2^-9. Exponent15 has finite entries
/// through code126; code127 is reserved for NaN and is never selected.
fn magnitude_units(code: u8) -> u32 {
    let exponent = (code >> 3) as u32;
    let fraction = (code & 7) as u32;
    if exponent == 0 {
        fraction
    } else {
        (8 + fraction) << (exponent - 1)
    }
}

/// Exact positive binary32 encoding of the small public dyadic n*2^power.
fn dyadic_bits(n: u32, power: i32) -> u32 {
    if n == 0 {
        return 0;
    }
    let msb = 31 - n.leading_zeros();
    let exponent = msb as i32 + power;
    debug_assert!((-126..=127).contains(&exponent) && msb <= 23);
    (((exponent + 127) as u32) << 23) | ((n << (23 - msb)) & 0x7f_ffff)
}

fn intervals() -> ([u32; 127], [u32; 127]) {
    let lower = std::array::from_fn(|j| {
        if j == 0 {
            0
        } else {
            let midpoint =
                dyadic_bits(magnitude_units(j as u8 - 1) + magnitude_units(j as u8), -10);
            // An odd retained significand must lose the midpoint tie.
            midpoint + (j as u32 & 1)
        }
    });
    let upper = std::array::from_fn(|j| {
        if j == 126 {
            MAX_RAW
        } else {
            let midpoint =
                dyadic_bits(magnitude_units(j as u8) + magnitude_units(j as u8 + 1), -10);
            midpoint - (j as u32 & 1)
        }
    });
    (lower, upper)
}

/// Integer-only witness helper for finite |x|<=448. This is standard E4M3FN
/// RNE, including signed zero, not the repository's historical max480 format.
/// The circuit below proves the relation independently of this helper.
pub fn e4m3fn_rne(raw: u32) -> Result<u8, CircuitError> {
    let magnitude = raw & 0x7fff_ffff;
    if magnitude > MAX_RAW {
        return Err(CircuitError::Arithmetic(
            "E4M3FN conversion requires finite |x|<=448",
        ));
    }
    let (lower, _) = intervals();
    let index = lower
        .partition_point(|&threshold| threshold <= magnitude)
        .saturating_sub(1);
    Ok(index as u8 | ((raw >> 24) as u8 & 128))
}

/// Recheck the caller's raw-word representation so malformed WordWires cannot
/// detach the constrained sign/magnitude bits from the public-boundary word.
fn linked_word(b: &mut Builder, input: &WordWires) -> Result<u32, CircuitError> {
    if input.raw >= b.c.witness.len() || input.bits.iter().any(|&wire| wire >= b.c.witness.len()) {
        return Err(CircuitError::Shape);
    }
    let value = b.value(input.raw);
    if value > u32::MAX as u64 {
        return Err(CircuitError::Arithmetic("noncanonical raw binary32 word"));
    }
    for &wire in &input.bits {
        b.c.assert_boolean(wire);
    }
    let reconstructed = b.linear(
        input
            .bits
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    b.equal(input.raw, reconstructed);
    Ok(value as u32)
}

fn magnitude_wire(b: &mut Builder, input: &WordWires) -> Wire {
    b.linear(
        input.bits[..31]
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    )
}

/// Enforce |master|<=0.5 on the original raw FP32 master, including all finite
/// subnormals and both zero signs. This is an actual integer comparison inside
/// the program, not a host-only domain filter. Out-of-domain raw words produce
/// unsatisfied constraints; malformed WordWires return an error.
pub fn constrain_abs_at_most_half(
    circuit: &mut Circuit,
    input: &WordWires,
) -> Result<(), CircuitError> {
    let mut b = builder(circuit)?;
    let raw = linked_word(&mut b, input)?;
    let magnitude = magnitude_wire(&mut b, input);
    let slack = b.range(HALF_RAW.wrapping_sub(raw & 0x7fff_ffff) as u64, 32);
    let actual = b.linear(vec![(magnitude, B::one()), (slack, B::one())]);
    let bound = b.constant(HALF_RAW as u64);
    // All terms lie below2^33, far below the Goldilocks modulus: a wrapped
    // unsigned witness cannot turn a false inequality into a field equality.
    b.equal(actual, bound);
    *circuit = b.c;
    Ok(())
}

struct ConversionWires {
    output: WordWires,
    #[cfg(test)]
    lower_slack: Wire,
    #[cfg(test)]
    upper_slack: Wire,
}

fn append_builder(
    b: &mut Builder,
    input: &WordWires,
    expected_code: u8,
) -> Result<ConversionWires, CircuitError> {
    let raw = linked_word(b, input)?;
    let (code, code_bits) = b.bits(expected_code as u64, 8);
    b.equal(code_bits[7], input.bits[31]);
    let index = (expected_code & 127) as usize;
    let selectors = (0..127).map(|j| b.boolean(j == index)).collect::<Vec<_>>();
    let sum = b.linear(selectors.iter().map(|&wire| (wire, B::one())).collect());
    b.equal(sum, 0); //Wire0 is constrained to field one.
    let selected = b.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(j, &wire)| (wire, B::from(j as u64)))
            .collect(),
    );
    let signed = b.linear(vec![
        (selected, B::one()),
        (input.bits[31], B::from(128u64)),
    ]);
    b.equal(code, signed);

    let (lower, upper) = intervals();
    let lo = b.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(j, &wire)| (wire, B::from(lower[j] as u64)))
            .collect(),
    );
    let hi = b.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(j, &wire)| (wire, B::from(upper[j] as u64)))
            .collect(),
    );
    let abs = magnitude_wire(b, input);
    let magnitude = raw & 0x7fff_ffff;
    let hint_index = index.min(126);
    let lower_slack = b.range(magnitude.wrapping_sub(lower[hint_index]) as u64, 32);
    let upper_slack = b.range(upper[hint_index].wrapping_sub(magnitude) as u64, 32);
    let actual_lower = b.linear(vec![(lo, B::one()), (lower_slack, B::one())]);
    b.equal(abs, actual_lower);
    let actual_upper = b.linear(vec![(abs, B::one()), (upper_slack, B::one())]);
    b.equal(hi, actual_upper);
    // code<=255, while the represented floating-point value is not stored in
    // this output word. Return its8 constrained bits plus explicit zero wires.
    let zero = b.constant(0);
    let output = WordWires {
        raw: code,
        bits: std::array::from_fn(|i| if i < 8 { code_bits[i] } else { zero }),
    };
    Ok(ConversionWires {
        output,
        #[cfg(test)]
        lower_slack,
        #[cfg(test)]
        upper_slack,
    })
}

/// Append the standard finite E4M3FN RNE relation and return the FP8 byte as a
/// constrained32-bit integer word (high24 bits zero). `expected_code` is only
/// a witness hint, never a program constant. An incorrect or reserved NaN code
/// builds an unsatisfied circuit. Signed zeros and all conversion ties are
/// constrained; the finite-input policy rejects |input|>448 without saturation.
pub fn append_e4m3fn(
    circuit: &mut Circuit,
    input: &WordWires,
    expected_code: u8,
) -> Result<WordWires, CircuitError> {
    let mut b = builder(circuit)?;
    let wires = append_builder(&mut b, input, expected_code)?;
    *circuit = b.c;
    Ok(wires.output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(code: u8) -> u32 {
        assert_ne!(code & 127, 127);
        dyadic_bits(magnitude_units(code & 127), -9) | (((code >> 7) as u32) << 31)
    }

    fn circuit(raw: u32, code: u8) -> (Circuit, WordWires) {
        let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
        let input = b.word(raw);
        let output = append_e4m3fn(&mut b.c, &input, code).unwrap();
        (b.c, output)
    }

    #[test]
    fn standard_codepoints_and_signed_zeros_round_trip() {
        for sign in [0u8, 128] {
            for code in 0..127u8 {
                let byte = code | sign;
                assert_eq!(e4m3fn_rne(decode(byte)).unwrap(), byte);
                circuit(decode(byte), byte).0.check().unwrap();
            }
        }
        assert_eq!(decode(126), 448f32.to_bits());
        assert_eq!(decode(128), (-0.0f32).to_bits());
        assert_eq!(e4m3fn_rne(1).unwrap(), 0);
        assert_eq!(e4m3fn_rne(0x8000_0001).unwrap(), 128);
    }

    #[test]
    fn every_midpoint_and_neighbor_uses_ties_to_even() {
        for low in 0..126u8 {
            let a = f32::from_bits(decode(low));
            let z = f32::from_bits(decode(low + 1));
            let midpoint = ((a + z) * 0.5).to_bits(); //Exact public dyadic oracle.
            let even = if low & 1 == 0 { low } else { low + 1 };
            for sign in [0u8, 128] {
                for (raw, expected) in [
                    (midpoint - 1, low),
                    (midpoint, even),
                    (midpoint + 1, low + 1),
                ] {
                    assert_eq!(
                        e4m3fn_rne(raw | ((sign as u32) << 24)).unwrap(),
                        expected | sign
                    );
                }
            }
        }
    }

    #[test]
    fn every_admitted_bf16_word_matches_independent_nearest_code_search() {
        let positive = (0..127u8)
            .map(|code| f32::from_bits(decode(code)) as f64)
            .collect::<Vec<_>>();
        for bf16 in 0..=u16::MAX {
            let raw = (bf16 as u32) << 16;
            if raw & 0x7fff_ffff > MAX_RAW {
                assert!(e4m3fn_rne(raw).is_err());
                continue;
            }
            let value = f32::from_bits(raw & 0x7fff_ffff) as f64;
            let mut best = 0usize;
            let mut distance = value;
            for (code, &candidate) in positive.iter().enumerate().skip(1) {
                let error = (value - candidate).abs();
                if error < distance || (error == distance && code & 1 == 0) {
                    best = code;
                    distance = error;
                }
            }
            assert_eq!(
                e4m3fn_rne(raw).unwrap(),
                best as u8 | ((raw >> 24) as u8 & 128),
                "BF16 word{bf16:04x}"
            );
        }
    }

    #[test]
    fn actual_constraints_reject_wrong_ties_signs_and_reserved_codes() {
        for (raw, good, wrong) in [
            (8.5f32.to_bits(), 80, 81),
            ((-2f32.powi(-10)).to_bits(), 128, 129),
            (0.0f32.to_bits(), 0, 128),
            ((-0.0f32).to_bits(), 128, 0),
            (448f32.to_bits(), 126, 127),
            ((-448f32).to_bits(), 254, 255),
        ] {
            circuit(raw, good).0.check().unwrap();
            assert!(circuit(raw, wrong).0.check().is_err());
        }
    }

    #[test]
    fn changed_output_and_interval_slacks_are_rejected() {
        let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
        let input = b.word(0.265625f32.to_bits()); //Midpoint; even code40 wins.
        let wires =
            append_builder(&mut b, &input, e4m3fn_rne(0.265625f32.to_bits()).unwrap()).unwrap();
        b.c.check().unwrap();
        assert!(b.c.program.byte_queries.len() >= 8);
        for wire in [wires.output.raw, wires.lower_slack, wires.upper_slack] {
            let mut changed = b.c.clone();
            changed.witness[wire] += B::one();
            assert!(changed.check().is_err());
        }
        for &wire in &wires.output.bits[8..] {
            assert_eq!(b.value(wire), 0);
        }
    }

    #[test]
    fn finite_input_bound_and_overflow_are_circuit_constraints() {
        for raw in [MAX_RAW + 1, 0x7f7f_ffff, 0x7f80_0000, 0x7fc0_0000] {
            assert!(e4m3fn_rne(raw).is_err());
            for sign in [0, 0x8000_0000] {
                assert!(
                    circuit(raw | sign, 126 | ((sign >> 24) as u8))
                        .0
                        .check()
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn original_master_bound_preserves_tiny_words_and_both_zero_signs() {
        for raw in [0, 1, 0x0000_8000, 0x0001_0000, HALF_RAW - 1, HALF_RAW] {
            for sign in [0, 0x8000_0000] {
                let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
                let input = b.word(raw | sign);
                constrain_abs_at_most_half(&mut b.c, &input).unwrap();
                b.c.check().unwrap();
                assert_eq!(b.value(input.raw), (raw | sign) as u64);
            }
        }
        for raw in [HALF_RAW + 1, 0x3f80_0000, 0x7f80_0000, 0x7fc0_0000] {
            let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
            let input = b.word(raw);
            constrain_abs_at_most_half(&mut b.c, &input).unwrap();
            assert!(b.c.check().is_err());
        }
    }

    #[test]
    fn forged_word_bits_do_not_detach_input_from_conversion() {
        let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
        let input = b.word(0.5f32.to_bits());
        let another = b.word(0.25f32.to_bits());
        let forged = WordWires {
            raw: input.raw,
            bits: another.bits,
        };
        append_e4m3fn(&mut b.c, &forged, e4m3fn_rne(0.25f32.to_bits()).unwrap()).unwrap();
        assert!(b.c.check().is_err());
    }

    #[test]
    fn coherent_out_of_domain_word_and_wrapped_slack_fail_the_same_program() {
        let make = |raw| {
            let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
            let input = b.word(raw);
            constrain_abs_at_most_half(&mut b.c, &input).unwrap();
            b.c
        };
        let approved = make(HALF_RAW);
        approved.check().unwrap();
        for invalid in [HALF_RAW + 1, 0x7f80_0000, 0xff80_0000] {
            // Recompute every intermediate, input bit and unsigned slack. The
            // false ordering still fails the approved, unchanged program.
            let forged = make(invalid);
            assert_eq!(approved.program, forged.program);
            assert!(approved.program.check(&forged.witness).is_err());
        }
    }

    #[test]
    fn program_does_not_depend_on_private_values_or_code_hints() {
        let a = circuit(0, 0).0;
        let b = circuit((-0.28125f32).to_bits(), 169).0;
        assert_eq!(a.program, b.program);
        let mut a = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
        let a_word = a.word(0);
        constrain_abs_at_most_half(&mut a.c, &a_word).unwrap();
        let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
        let b_word = b.word((-0.5f32).to_bits());
        constrain_abs_at_most_half(&mut b.c, &b_word).unwrap();
        assert_eq!(a.c.program, b.c.program);
    }
}
