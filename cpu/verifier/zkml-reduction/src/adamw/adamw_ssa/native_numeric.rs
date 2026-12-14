//! Exact field-source gradient decoding for the typed SSA program.
//! Masters remain raw binary32 words; there is no numerical-master grid here.

use super::{B, Builder, CircuitError, UInt, Wire, WordWires};
use ark_ff::{Field, One, PrimeField};

pub const GOLDILOCKS_MODULUS: u64 = 18_446_744_069_414_584_321;

/// Inclusive canonical centered magnitude. The signed interval [-M,+M]
/// contains exactly p integers and therefore has no field-representation alias.
pub const MAX_CENTERED_MAGNITUDE: u64 = (GOLDILOCKS_MODULUS - 1) / 2;

/// Exclusive version of the same bound; this is NOT a power-of-two range.
pub const CENTERED_MAGNITUDE_EXCLUSIVE: u64 = MAX_CENTERED_MAGNITUDE + 1;

/// Inputs finer than the binary32 subnormal grid are deliberately unsupported.
pub const MAX_FRAC_BITS: u32 = 149;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DyadicDecode {
    pub field_word: u64,
    pub frac_bits: u32,
    pub negative: bool,
    pub magnitude: u64,
    pub fp32_bits: u32,
}

/// Diagnostic/executor helper only; acceptance relies on the constraints below.
/// The domain is a signed, centered, strictly bounded dyadic at an EXPLICIT
/// public fraction count. Every canonical residue has one centered lift, but
/// that lift is an explicitly declared development numerical relation; it is
/// not evidence of a no-wrap lift of the original real-valued derivative.
pub fn decode_public_dyadic(word: u64, frac_bits: u32) -> Result<DyadicDecode, CircuitError> {
    if word >= GOLDILOCKS_MODULUS || frac_bits > MAX_FRAC_BITS {
        return Err(CircuitError::Arithmetic("public dyadic encoding/domain"));
    }
    let scaled = (B::from(word) * B::from(2u64).pow([frac_bits as u64]))
        .into_bigint()
        .0[0];
    let negative = scaled > (GOLDILOCKS_MODULUS - 1) / 2;
    let magnitude = if negative {
        GOLDILOCKS_MODULUS - scaled
    } else {
        scaled
    };
    if magnitude >= CENTERED_MAGNITUDE_EXCLUSIVE {
        return Err(CircuitError::Arithmetic(
            "public dyadic magnitude exceeds canonical centered bound",
        ));
    }
    let fp32_bits = round_dyadic(negative, magnitude, frac_bits);
    Ok(DyadicDecode {
        field_word: word,
        frac_bits,
        negative,
        magnitude,
        fp32_bits,
    })
}

/// Integer-only RNE witness generation. With m<2^63 and f<=149, every positive
/// input is between the minimum subnormal and 2^63; overflow/underflow to zero
/// cannot occur. Correctness is independently enforced by midpoint constraints.
fn round_dyadic(negative: bool, magnitude: u64, frac_bits: u32) -> u32 {
    if magnitude == 0 {
        return 0;
    }
    let msb = 63 - magnitude.leading_zeros() as i32;
    let e = msb - frac_bits as i32;
    let mut lsb = (e - 23).max(-149);
    let shift = lsb + frac_bits as i32;
    let mut q = if shift <= 0 {
        magnitude << (-shift as u32)
    } else {
        let shift = shift as u32;
        let kept = magnitude >> shift;
        let rem = magnitude & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        kept + u64::from(rem > half || (rem == half && kept & 1 == 1))
    };
    if q == 1 << 24 {
        q >>= 1;
        lsb += 1;
    }
    let sign = if negative { 0x8000_0000 } else { 0 };
    if q < 1 << 23 {
        sign | q as u32
    } else {
        sign | (((lsb + 150) as u32) << 23) | (q as u32 & 0x007f_ffff)
    }
}

pub const DEVELOPMENT_FRAC_BITS: u32 = 20;

#[derive(Clone, Debug)]
pub struct CanonicalFieldWires {
    pub value: Wire,
    pub bits: [Wire; 64],
    pub upper_all_ones: Wire,
}

#[derive(Clone, Debug)]
pub struct PrivateDyadicWires {
    pub sign: Wire,
    pub magnitude: Wire,
    pub magnitude_bits: Vec<Wire>,
    pub centered_bound_delta: Wire,
    pub input_raw: Wire,
}

pub(super) fn append_canonical_field(b: &mut Builder, raw: u64) -> CanonicalFieldWires {
    let (value, bits) = b.bits(raw, 64);
    let bits: [Wire; 64] = bits.try_into().unwrap();
    // p = 0xffffffff00000001. A 64-bit integer is <p exactly when its
    // upper half is <0xffffffff, or its upper half is all ones and lower
    // half is zero. Booleanity is already enforced by bits().
    let mut upper_all_ones = bits[32];
    for &bit in &bits[33..] {
        upper_all_ones = b.mul(upper_all_ones, bit);
    }
    let lower = b.linear(
        bits[..32]
            .iter()
            .enumerate()
            .map(|(i, &bit)| (bit, B::from(1u64 << i)))
            .collect(),
    );
    {
        let left_value = b.c.linear_sum(vec![(upper_all_ones, B::one())]);
        let right_value = b.c.linear_sum(vec![(lower, B::one())]);
        let product = b.c.product(left_value, right_value);
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    CanonicalFieldWires {
        value,
        bits,
        upper_all_ones,
    }
}

pub(super) fn append_private_dyadic(
    b: &mut Builder,
    word: &WordWires,
    field: &CanonicalFieldWires,
    raw: u64,
) -> Result<PrivateDyadicWires, CircuitError> {
    let d = decode_public_dyadic(raw, DEVELOPMENT_FRAC_BITS)?;
    if d.magnitude >= CENTERED_MAGNITUDE_EXCLUSIVE {
        return Err(CircuitError::Arithmetic("private dyadic centered domain"));
    }
    let sign = b.boolean(d.negative);
    let (magnitude, bits) = b.bits(d.magnitude, 63);
    let delta_value = MAX_CENTERED_MAGNITUDE - d.magnitude;
    let (delta, _) = b.bits(delta_value, 63);
    // Both integers are <2^63. Their sum cannot be M+p, so this field
    // equality implies the integer equality m+delta=M and hence m<=M.
    {
        let left_value = b.c.linear_sum(vec![
            (magnitude, B::one()),
            (delta, B::one()),
            (0, -B::from(MAX_CENTERED_MAGNITUDE)),
        ]);
        let product = left_value;
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    // The field value is a PRIVATE WIRE, never a coefficient or constant.
    {
        let left_value = b.c.linear_sum(vec![(0, B::one()), (sign, -B::from(2u64))]);
        let right_value = b.c.linear_sum(vec![(magnitude, B::one())]);
        let product = b.c.product(left_value, right_value);
        let expected = b.c.linear_sum(vec![(
            field.value,
            B::from(2u64).pow([DEVELOPMENT_FRAC_BITS as u64]),
        )]);
        b.c.assert_equal(product, expected);
    }
    let zero = b.is_zero(magnitude);
    let negative_zero = b.mul(sign, zero);
    b.assert_zero(negative_zero);
    b.equal(word.bits[31], sign);
    let limbs = bits
        .chunks(16)
        .map(|chunk| {
            b.linear(
                chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| (w, B::from(1u64 << i)))
                    .collect(),
            )
        })
        .collect();
    // midpoint_bounds stores twice the adjacent-float midpoints. Compare
    // 2*|x| in units 2^-149, including exact nearest-even tie handling.
    let twice = b.uint_shift(&UInt { limbs }, (150 - DEVELOPMENT_FRAC_BITS) as usize);
    let (lower, upper) = b.midpoint_bounds(word);
    b.round_interval(&twice, &lower, &upper, word);
    Ok(PrivateDyadicWires {
        sign,
        magnitude,
        magnitude_bits: bits,
        centered_bound_delta: delta,
        input_raw: word.raw,
    })
}

fn append_private_dyadic_profile(
    b: &mut Builder,
    word: &WordWires,
    field: &CanonicalFieldWires,
    raw: u64,
    fraction: u32,
    magnitude_bits: usize,
) -> Result<PrivateDyadicWires, CircuitError> {
    let d = decode_public_dyadic(raw, fraction)?;
    if d.magnitude >= CENTERED_MAGNITUDE_EXCLUSIVE {
        return Err(CircuitError::Arithmetic("private dyadic centered domain"));
    }
    if !(1..=55).contains(&magnitude_bits) || fraction > MAX_FRAC_BITS {
        return Err(CircuitError::Shape);
    }
    let sign = b.boolean(d.negative);
    let (magnitude, bits) = b.bits(d.magnitude, 63);
    // A declared small integer interval makes the source lift unique.
    let (small, _) = b.bits(d.magnitude, magnitude_bits);
    b.equal(magnitude, small);
    let delta_value = MAX_CENTERED_MAGNITUDE - d.magnitude;
    let (delta, _) = b.bits(delta_value, 63);
    // Both integers are <2^63. Their sum cannot be M+p, so this field
    // equality implies the integer equality m+delta=M and hence m<=M.
    {
        let left_value = b.c.linear_sum(vec![
            (magnitude, B::one()),
            (delta, B::one()),
            (0, -B::from(MAX_CENTERED_MAGNITUDE)),
        ]);
        let product = left_value;
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    // The field value is a PRIVATE WIRE, never a coefficient or constant.
    {
        let left_value = b.c.linear_sum(vec![(0, B::one()), (sign, -B::from(2u64))]);
        let right_value = b.c.linear_sum(vec![(magnitude, B::one())]);
        let product = b.c.product(left_value, right_value);
        let expected =
            b.c.linear_sum(vec![(field.value, B::from(2u64).pow([fraction as u64]))]);
        b.c.assert_equal(product, expected);
    }
    let zero = b.is_zero(magnitude);
    let negative_zero = b.mul(sign, zero);
    b.assert_zero(negative_zero);
    b.equal(word.bits[31], sign);
    let limbs = bits
        .chunks(16)
        .map(|chunk| {
            b.linear(
                chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| (w, B::from(1u64 << i)))
                    .collect(),
            )
        })
        .collect();
    // midpoint_bounds stores twice the adjacent-float midpoints. Compare
    // 2*|x| in units 2^-149, including exact nearest-even tie handling.
    let twice = b.uint_shift(&UInt { limbs }, (150 - fraction) as usize);
    let (lower, upper) = b.midpoint_bounds(word);
    b.round_interval(&twice, &lower, &upper, word);
    Ok(PrivateDyadicWires {
        sign,
        magnitude,
        magnitude_bits: bits,
        centered_bound_delta: delta,
        input_raw: word.raw,
    })
}

/// Public, verifier-owned numerical meaning for one committed field source.
/// Derived forward values additionally need a no-wrap argument from their
/// authenticated operands; this gadget alone does not establish that argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceProfile {
    pub fraction: u32,
    pub magnitude_bits: usize,
}
#[derive(Clone, Debug)]
pub struct SourceConversions {
    pub circuit: super::Circuit,
    pub source_fields: Vec<Wire>,
    pub words: Vec<WordWires>,
}
/// Range-check a bounded exact dyadic source and prove its RNE binary32 image.
/// Profiles are public program parameters; source values and words are private.
/// Unlike the historical gradient interface this has no mandatory F20 scale.
pub fn compile_source_conversions(
    profiles: &[SourceProfile],
    values: &[u64],
    raw_words: &[u32],
) -> Result<SourceConversions, CircuitError> {
    if profiles.is_empty()
        || profiles.len() != values.len()
        || values.len() != raw_words.len()
        || profiles.len() > 1024
        || profiles
            .iter()
            .any(|p| p.fraction > MAX_FRAC_BITS || !(1..=55).contains(&p.magnitude_bits))
        || values.iter().any(|&v| v >= GOLDILOCKS_MODULUS)
    {
        return Err(CircuitError::Shape);
    }
    let mut b = Builder::new_with_range_mode(super::RangeMode::ByteLookupGkr);
    let mut fields = Vec::with_capacity(values.len());
    let mut words = Vec::with_capacity(values.len());
    for ((profile, &value), &raw) in profiles.iter().zip(values).zip(raw_words) {
        let field = append_canonical_field(&mut b, value);
        let word = b.word(raw);
        append_private_dyadic_profile(
            &mut b,
            &word,
            &field,
            value,
            profile.fraction,
            profile.magnitude_bits,
        )?;
        fields.push(field.value);
        words.push(word);
    }
    Ok(SourceConversions {
        circuit: b.c,
        source_fields: fields,
        words,
    })
}

#[cfg(test)]
mod numerical_boundary_tests {
    use super::super::{Circuit, RangeMode};
    use super::*;
    use ark_ff::{One, Zero};

    fn builder() -> Builder {
        Builder::new_with_range_mode(RangeMode::ByteLookupGkr)
    }
    #[test]
    fn canonical_field_accepts_the_full_canonical_domain_edges() {
        for raw in [
            0,
            1,
            0xffff_fffe_ffff_ffff,
            GOLDILOCKS_MODULUS - 2,
            GOLDILOCKS_MODULUS - 1,
        ] {
            let mut b = builder();
            let wires = append_canonical_field(&mut b, raw);
            b.c.check().unwrap();
            assert_eq!(b.value(wires.value), raw);
        }
    }
    #[test]
    fn canonical_field_rejects_modulus_bit_representation_aliases() {
        // Exercise the internal constrained representation rather than relying
        // on the public decoder's host-domain refusal.
        for raw in [GOLDILOCKS_MODULUS, GOLDILOCKS_MODULUS + 1, u64::MAX] {
            let mut b = builder();
            append_canonical_field(&mut b, raw);
            assert!(b.c.check().is_err(), "noncanonical field bits accepted");
            assert!(decode_public_dyadic(raw, DEVELOPMENT_FRAC_BITS).is_err());
        }
    }
    #[test]
    fn canonical_field_gadget_has_private_value_independent_program() {
        let compile = |raw| {
            let mut b = builder();
            append_canonical_field(&mut b, raw);
            b.c
        };
        let zero = compile(0);
        for raw in [1, GOLDILOCKS_MODULUS - 1, u64::MAX] {
            let other = compile(raw);
            assert_eq!(zero.witness.len(), other.witness.len());
            assert_eq!(zero.program, other.program);
        }
    }
    fn dyadic(
        source: u64,
        supplied_float: Option<u32>,
    ) -> (Circuit, CanonicalFieldWires, PrivateDyadicWires) {
        let decoded = decode_public_dyadic(source, DEVELOPMENT_FRAC_BITS).unwrap();
        let mut b = builder();
        let word = b.word(supplied_float.unwrap_or(decoded.fp32_bits));
        let field = append_canonical_field(&mut b, source);
        let refinement = append_private_dyadic(&mut b, &word, &field, source).unwrap();
        (b.c, field, refinement)
    }
    #[test]
    fn centered_private_dyadic_refinement_edges_and_program_are_checked() {
        let unit = B::from(1u64 << DEVELOPMENT_FRAC_BITS).inverse().unwrap();
        let positive_edge = B::from(MAX_CENTERED_MAGNITUDE) * unit;
        let values = [
            B::zero(),
            B::one(),
            -B::one(),
            unit,
            -unit,
            positive_edge,
            -positive_edge,
        ];
        let mut topology = None;
        for source in values {
            let raw = source.into_bigint().0[0];
            let decoded = decode_public_dyadic(raw, DEVELOPMENT_FRAC_BITS).unwrap();
            let (c, _, refinement) = dyadic(raw, None);
            c.check().unwrap();
            assert_eq!(c.witness[refinement.input_raw], B::from(decoded.fp32_bits));
            assert_eq!(c.witness[refinement.magnitude], B::from(decoded.magnitude));
            if let Some(expected) = &topology {
                assert_eq!(&c.program, expected);
            } else {
                topology = Some(c.program.clone());
            }
        }
        // Field zero has one canonical positive-zero gradient interpretation;
        // the separately committed FP32 master path preserves signed zeros.
        assert!(dyadic(0, Some(0x8000_0000)).0.check().is_err());
        assert!(decode_public_dyadic(0, MAX_FRAC_BITS + 1).is_err());
    }
    #[test]
    fn private_dyadic_bits_sign_bounds_and_wrong_float_claim_are_rejected() {
        let raw = B::from(8u64).inverse().unwrap().into_bigint().0[0];
        let (c, field, refinement) = dyadic(raw, None);
        c.check().unwrap();
        for wire in [
            field.value,
            field.bits[0],
            field.upper_all_ones,
            refinement.sign,
            refinement.magnitude,
            refinement.magnitude_bits[0],
            refinement.centered_bound_delta,
            refinement.input_raw,
        ] {
            let mut changed = c.clone();
            changed.witness[wire] += B::one();
            assert!(
                changed.check().is_err(),
                "unbound private numerical wire {wire}"
            );
        }
        let expected = decode_public_dyadic(raw, DEVELOPMENT_FRAC_BITS)
            .unwrap()
            .fp32_bits;
        assert!(dyadic(raw, Some(expected ^ 1)).0.check().is_err());
    }
}

#[cfg(test)]
mod source_conversion_tests {
    use super::*;
    use ark_ff::{Field, One, PrimeField};
    fn field(negative: bool, m: u64, frac: u32) -> u64 {
        let x = B::from(m) / B::from(2u64).pow([frac as u64]);
        (if negative { -x } else { x }).into_bigint().0[0]
    }
    #[test]
    fn bounded_forward_sources_round_exactly_at_normal_subnormal_and_tie_boundaries() {
        for (negative, magnitude, fraction, width) in [
            (false, 0, 0, 1),
            (true, 3, 1, 3),
            (false, 16_777_217, 24, 26), // halfway -> even lower
            (false, 16_777_219, 24, 26), // halfway -> even upper
            (true, 16_777_217, 24, 26),
            (false, 1, 149, 1),
            (true, 1, 149, 1),
            (false, (1u64 << 54) - 1, 43, 55),
        ] {
            let value = field(negative, magnitude, fraction);
            let expected = round_dyadic(negative, magnitude, fraction);
            let compiled = compile_source_conversions(
                &[SourceProfile {
                    fraction,
                    magnitude_bits: width,
                }],
                &[value],
                &[expected],
            )
            .unwrap();
            compiled.circuit.check().unwrap();
            assert_eq!(
                compiled.circuit.witness[compiled.source_fields[0]],
                B::from(value)
            );
            assert_eq!(
                compiled.circuit.witness[compiled.words[0].raw],
                B::from(expected)
            );
            let wrong = compile_source_conversions(
                &[SourceProfile {
                    fraction,
                    magnitude_bits: width,
                }],
                &[value],
                &[expected ^ 1],
            )
            .unwrap();
            assert!(
                wrong.circuit.check().is_err(),
                "one ULP source conversion accepted"
            );
        }
    }
    #[test]
    fn source_program_is_witness_independent_and_checks_field_and_output_boundaries() {
        let profile = [SourceProfile {
            fraction: 20,
            magnitude_bits: 22,
        }];
        let a =
            compile_source_conversions(&profile, &[field(false, 1 << 20, 20)], &[1f32.to_bits()])
                .unwrap();
        let b = compile_source_conversions(
            &profile,
            &[field(true, 3 << 19, 20)],
            &[(-1.5f32).to_bits()],
        )
        .unwrap();
        assert_eq!(a.circuit.program, b.circuit.program);
        assert_eq!(a.source_fields, b.source_fields);
        assert_eq!(a.words[0].raw, b.words[0].raw);
        for wire in [a.source_fields[0], a.words[0].raw, a.words[0].bits[31]] {
            let mut bad = a.circuit.witness.clone();
            bad[wire] += B::one();
            assert!(a.circuit.program.check(&bad).is_err());
        }
    }
    #[test]
    fn source_bounds_reject_aliases_negative_zero_and_values_outside_declared_grid() {
        let small = [SourceProfile {
            fraction: 0,
            magnitude_bits: 3,
        }];
        let overflow = compile_source_conversions(&small, &[8], &[8f32.to_bits()]).unwrap();
        assert!(overflow.circuit.check().is_err());
        let minus_zero = compile_source_conversions(&small, &[0], &[0x80000000]).unwrap();
        assert!(minus_zero.circuit.check().is_err());
        // A half cannot be silently treated as an F0 integer. Its centered
        // scaled magnitude lies outside the declared 3-bit domain.
        let half = field(false, 1, 1);
        let off_grid = compile_source_conversions(&small, &[half], &[0.5f32.to_bits()]).unwrap();
        assert!(off_grid.circuit.check().is_err());
        assert!(compile_source_conversions(&small, &[GOLDILOCKS_MODULUS], &[0]).is_err());
        assert!(
            compile_source_conversions(
                &[SourceProfile {
                    fraction: 150,
                    magnitude_bits: 3
                }],
                &[0],
                &[0]
            )
            .is_err()
        );
        assert!(
            compile_source_conversions(
                &[SourceProfile {
                    fraction: 0,
                    magnitude_bits: 56
                }],
                &[0],
                &[0]
            )
            .is_err()
        );
    }
}
